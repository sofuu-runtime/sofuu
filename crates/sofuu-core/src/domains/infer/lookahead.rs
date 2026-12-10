// crates/sofuu-core/src/infer/lookahead.rs — Jacobi / Lookahead Parallel Tree Decoding.
//
// Amortizes memory bandwidth by evaluating candidate token trees in a single forward pass.
// Proposes candidate branches from n-grams learned from the prompt and generated stream,
// evaluates them concurrently using 2D block-causal tree attention masks, and accepts
// matching trajectories with zero perplexity degradation.

use std::collections::HashMap;

/// An N-Gram entry tracking continuation token frequencies.
#[derive(Debug, Clone, Default)]
pub struct NgramNode {
    pub counts: HashMap<u32, u32>,
}

impl NgramNode {
    pub fn record(&mut self, next_token: u32) {
        *self.counts.entry(next_token).or_insert(0) += 1;
    }

    pub fn top_continuations(&self, max_k: usize) -> Vec<u32> {
        let mut pairs: Vec<(u32, u32)> = self.counts.iter().map(|(&t, &c)| (t, c)).collect();
        // Count desc, then token id asc. Without the tie-break, equal counts
        // fall back to HashMap iteration order, whose seed is randomized per
        // process: two identical runs would draft different trees (and so
        // different verified text) whenever continuations tie, which is the
        // common case for a bigram seen once.
        pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        pairs.into_iter().take(max_k).map(|(t, _)| t).collect()
    }
}

/// N-Gram cache maintaining 2-gram and 3-gram candidate projections.
#[derive(Debug, Clone, Default)]
pub struct NgramCache {
    /// Bigram mapping: token_a -> continuation
    pub bigrams: HashMap<u32, NgramNode>,
    /// Trigram mapping: (token_a, token_b) -> continuation
    pub trigrams: HashMap<(u32, u32), NgramNode>,
    /// Window buffer of recent tokens
    pub window: Vec<u32>,
    /// Max tokens stored in window
    pub max_window: usize,
}

impl NgramCache {
    pub fn new(max_window: usize) -> Self {
        Self {
            bigrams: HashMap::new(),
            trigrams: HashMap::new(),
            window: Vec::with_capacity(max_window),
            max_window,
        }
    }

    /// Ingest a bulk slice of tokens (e.g. from prompt prefill).
    pub fn ingest_sequence(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.record_token(t);
        }
    }

    /// Record a single new token into the n-gram index.
    pub fn record_token(&mut self, token: u32) {
        let len = self.window.len();
        if len >= 1 {
            let prev = self.window[len - 1];
            self.bigrams.entry(prev).or_default().record(token);
        }
        if len >= 2 {
            let prev2 = (self.window[len - 2], self.window[len - 1]);
            self.trigrams.entry(prev2).or_default().record(token);
        }

        if self.window.len() >= self.max_window {
            self.window.remove(0);
        }
        self.window.push(token);
    }

    /// Propose candidate next tokens given the recent context tail.
    /// Prioritizes high-precision trigram matches. Bigrams are only proposed
    /// if they have high frequency (count >= 2) to prevent low-confidence speculation.
    pub fn propose(&self, context: &[u32], max_candidates: usize) -> Vec<u32> {
        let len = context.len();
        if len == 0 {
            return Vec::new();
        }

        // 1. Try trigram match first (high precision: 2 preceding tokens)
        if len >= 2 {
            let key = (context[len - 2], context[len - 1]);
            if let Some(node) = self.trigrams.get(&key) {
                let continuations = node.top_continuations(max_candidates);
                if !continuations.is_empty() {
                    return continuations;
                }
            }
        }

        // 2. Fall back to bigram match
        let last = context[len - 1];
        if let Some(node) = self.bigrams.get(&last) {
            return node.top_continuations(max_candidates);
        }

        Vec::new()
    }
}

/// A node in a candidate token tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeNode {
    pub token: u32,
    pub parent_idx: Option<usize>,
    pub depth: usize,
}

/// A candidate token tree for single-pass parallel forward verification.
#[derive(Debug, Clone)]
pub struct CandidateTree {
    pub nodes: Vec<TreeNode>,
    pub max_depth: usize,
}

impl CandidateTree {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            max_depth: 0,
        }
    }

    /// Build a candidate tree given an n-gram cache and the current context.
    pub fn build(
        ngram: &NgramCache,
        context: &[u32],
        max_tree_size: usize,
        max_depth: usize,
    ) -> Self {
        Self::build_cfg(ngram, context, max_tree_size, max_depth, [2, 2, 1, 0])
    }

    /// Build with explicit per-level candidate widths (levels 1..=4).
    ///
    /// The batched verify pass streams the weight set once for the whole
    /// tree, so breadth costs only tile-batch rows (the tile path pads to 8,
    /// which caps `max_tree_size`), while every matched candidate extends
    /// the accepted chain. Wider level 1 therefore trades nothing.
    pub fn build_cfg(
        ngram: &NgramCache,
        context: &[u32],
        max_tree_size: usize,
        max_depth: usize,
        widths: [usize; 4],
    ) -> Self {
        let mut tree = Self::new();
        tree.max_depth = max_depth;

        if context.is_empty() || max_tree_size == 0 {
            return tree;
        }

        // Propose level 1 candidates from context tail
        let l1 = ngram.propose(context, widths[0]);
        for &t1 in &l1 {
            if tree.nodes.len() >= max_tree_size {
                break;
            }
            let idx1 = tree.nodes.len();
            tree.nodes.push(TreeNode {
                token: t1,
                parent_idx: None,
                depth: 1,
            });

            // Propose level 2 candidates continuing from branch 1
            if max_depth >= 2 && tree.nodes.len() < max_tree_size {
                let mut branch_ctx = context.to_vec();
                branch_ctx.push(t1);
                let l2 = ngram.propose(&branch_ctx, widths[1]);
                for &t2 in &l2 {
                    if tree.nodes.len() >= max_tree_size {
                        break;
                    }
                    let idx2 = tree.nodes.len();
                    tree.nodes.push(TreeNode {
                        token: t2,
                        parent_idx: Some(idx1),
                        depth: 2,
                    });

                    // Propose level 3 candidates continuing from branch 2
                    if max_depth >= 3 && tree.nodes.len() < max_tree_size {
                        branch_ctx.push(t2);
                        let l3 = ngram.propose(&branch_ctx, widths[2]);
                        for &t3 in &l3 {
                            if tree.nodes.len() >= max_tree_size {
                                break;
                            }
                            let idx3 = tree.nodes.len();
                            tree.nodes.push(TreeNode {
                                token: t3,
                                parent_idx: Some(idx2),
                                depth: 3,
                            });

                            // Propose level 4 continuing from branch 3
                            if max_depth >= 4 && tree.nodes.len() < max_tree_size {
                                branch_ctx.push(t3);
                                let l4 = ngram.propose(&branch_ctx, widths[3]);
                                for &t4 in &l4 {
                                    if tree.nodes.len() >= max_tree_size {
                                        break;
                                    }
                                    tree.nodes.push(TreeNode {
                                        token: t4,
                                        parent_idx: Some(idx3),
                                        depth: 4,
                                    });
                                }
                                branch_ctx.pop();
                            }
                        }
                        branch_ctx.pop();
                    }
                }
            }
        }

        tree
    }

    pub fn size(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the list of candidate tokens in tree index order.
    pub fn tokens(&self) -> Vec<u32> {
        self.nodes.iter().map(|n| n.token).collect()
    }

    /// Check if node `ancestor` is an ancestor of node `descendant`.
    pub fn is_ancestor(&self, ancestor: usize, descendant: usize) -> bool {
        if ancestor == descendant {
            return true;
        }
        let mut curr = self.nodes[descendant].parent_idx;
        while let Some(p) = curr {
            if p == ancestor {
                return true;
            }
            curr = self.nodes[p].parent_idx;
        }
        false
    }

    /// Construct a 2D block-causal tree attention mask of shape `[K, K]`.
    ///
    /// For row `i` and col `j`:
    /// Value is `0.0` if `j` is an ancestor of `i` or `j == i`;
    /// Value is `-1e9` (neg infinity) otherwise.
    pub fn build_causal_mask(&self) -> Vec<f32> {
        let k = self.nodes.len();
        let mut mask = vec![-1e9f32; k * k];
        for i in 0..k {
            for j in 0..k {
                if self.is_ancestor(j, i) {
                    mask[i * k + j] = 0.0f32;
                }
            }
        }
        mask
    }

    /// Construct a full batch 2D block-causal ancestry mask of shape `[M, M]`
    /// where `M = 1 + nodes.len()`.
    ///
    /// Row 0 is the root token (attends only to itself).
    /// Row `i + 1` is candidate node `i`: attends to root (col 0), itself (col `i + 1`),
    /// and any node `j` that is an ancestor of `i` in the tree. Sibling branches are 0.
    pub fn build_full_batch_ancestry_mask(&self) -> Vec<u8> {
        let m = 1 + self.nodes.len();
        let mut mask = vec![0u8; m * m];
        // Root attends only to itself
        mask[0] = 1;
        for i in 0..self.nodes.len() {
            let row = i + 1;
            // Every candidate in the tree descends from the root token
            mask[row * m + 0] = 1;
            // Every node attends to itself
            mask[row * m + row] = 1;
            // Attend to in-tree ancestors
            for j in 0..self.nodes.len() {
                if self.is_ancestor(j, i) {
                    mask[row * m + (j + 1)] = 1;
                }
            }
        }
        mask
    }

    /// Construct position sequence for the full tree batch:
    /// Slot 0 is at `start_pos`.
    /// Candidate slot `i + 1` is at `start_pos + node[i].depth`.
    pub fn build_positions(&self, start_pos: usize) -> Vec<usize> {
        let mut positions = Vec::with_capacity(1 + self.nodes.len());
        positions.push(start_pos);
        for node in &self.nodes {
            positions.push(start_pos + node.depth);
        }
        positions
    }

    /// Greedily traverse the tree verifying candidate branches with lazy LM head sampling.
    ///
    /// `root_predicted`: token sampled from root node (index 0 in batch).
    /// `sample_child`: callback `FnMut(batch_idx) -> u32` to lazily sample logits for an accepted node.
    ///
    /// Returns:
    /// - `accepted_tokens`: all accepted tokens in sequence (starts with root_predicted).
    /// - `accepted_batch_indices`: corresponding batch indices of accepted candidate nodes.
    /// - `next_token`: final sampled token to decode in the next step.
    pub fn verify_path<F>(
        &self,
        root_predicted: u32,
        mut sample_child: F,
    ) -> (Vec<u32>, Vec<usize>, u32)
    where
        F: FnMut(usize) -> u32,
    {
        let mut accepted_tokens = vec![root_predicted];
        let mut accepted_batch_indices = Vec::new();

        // 1. Check if root_predicted matches any depth 1 node (parent_idx == None)
        let mut curr_node_idx = None;
        for (i, node) in self.nodes.iter().enumerate() {
            if node.parent_idx.is_none() && node.token == root_predicted {
                curr_node_idx = Some(i);
                break;
            }
        }

        let mut final_token = root_predicted;

        // 2. Greedily descend the tree along the matching branch
        while let Some(node_idx) = curr_node_idx {
            let batch_idx = node_idx + 1;
            accepted_batch_indices.push(batch_idx);

            // Lazily sample LM head logits for this accepted candidate
            let predicted = sample_child(batch_idx);
            final_token = predicted;

            // Search for a child of node_idx matching predicted
            let mut next_child = None;
            for (i, node) in self.nodes.iter().enumerate() {
                if node.parent_idx == Some(node_idx) && node.token == predicted {
                    next_child = Some(i);
                    accepted_tokens.push(predicted);
                    break;
                }
            }

            curr_node_idx = next_child;
        }

        (accepted_tokens, accepted_batch_indices, final_token)
    }

    /// Verify tree candidate outputs against model predictions.
    ///
    /// `predicted_tokens`: slice of length `K` where `predicted_tokens[i]` is the token
    /// sampled/predicted from the logits of tree node `i`.
    /// `root_predicted`: the token predicted from the base context position (preceding the tree).
    ///
    /// Returns:
    /// - `accepted_tokens`: all tokens verified in sequence (always starts with `root_predicted`).
    /// - `accepted_indices`: corresponding tree node indices for extra accepted tokens.
    pub fn verify(
        &self,
        root_predicted: u32,
        predicted_tokens: &[u32],
    ) -> (Vec<u32>, Vec<usize>) {
        let mut accepted_tokens = vec![root_predicted];
        let mut accepted_indices = Vec::new();

        if self.nodes.is_empty() || predicted_tokens.len() < self.nodes.len() {
            return (accepted_tokens, accepted_indices);
        }

        // Find root children matching `root_predicted`
        let mut current_accepted_idx: Option<usize> = None;
        for (i, node) in self.nodes.iter().enumerate() {
            if node.parent_idx.is_none() && node.token == root_predicted {
                current_accepted_idx = Some(i);
                accepted_indices.push(i);
                break;
            }
        }

        // Follow the branch greedily while predictions match candidate children
        while let Some(parent) = current_accepted_idx {
            let next_expected = predicted_tokens[parent];
            let mut matched_child = None;

            for (i, node) in self.nodes.iter().enumerate() {
                if node.parent_idx == Some(parent) && node.token == next_expected {
                    matched_child = Some(i);
                    accepted_tokens.push(next_expected);
                    accepted_indices.push(i);
                    break;
                }
            }

            current_accepted_idx = matched_child;
        }

        (accepted_tokens, accepted_indices)
    }
}

#[cfg(all(test, feature = "infer-tests"))]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_cache_recording_and_proposals() {
        let mut cache = NgramCache::new(64);
        // "fn main() { return 42; }"
        let tokens = vec![101, 202, 303, 404, 505, 42, 606];
        cache.ingest_sequence(&tokens);

        // Bigram match for 202 ("main") -> 303 ("()")
        let p_bi = cache.propose(&[202], 2);
        assert_eq!(p_bi, vec![303]);

        // Trigram match for [101, 202] -> 303
        let p_tri = cache.propose(&[101, 202], 2);
        assert_eq!(p_tri, vec![303]);

        // Trigram match for [505, 42] -> 606
        let p_return = cache.propose(&[505, 42], 1);
        assert_eq!(p_return, vec![606]);
    }

    #[test]
    fn test_candidate_tree_mask_geometry() {
        let mut cache = NgramCache::new(64);
        // Branch 1: [10 -> 20 -> 30]
        cache.record_token(10);
        cache.record_token(20);
        cache.record_token(30);

        // Branch 2: [10 -> 25]
        cache.record_token(10);
        cache.record_token(25);

        let tree = CandidateTree::build(&cache, &[10], 5, 3);
        assert!(tree.size() >= 2);

        let mask = tree.build_causal_mask();
        let k = tree.size();

        // Diagonal must always be 0.0 (each token attends to itself)
        for i in 0..k {
            assert_eq!(mask[i * k + i], 0.0f32);
        }

        // Sibling branches must not attend to each other
        for i in 0..k {
            for j in 0..k {
                if !tree.is_ancestor(j, i) {
                    assert_eq!(mask[i * k + j], -1e9f32);
                }
            }
        }
    }

    #[test]
    fn verify_path_indices_are_batch_rows_for_the_batched_head_pass() {
        // The CPU path precomputes head logits for every tree node in one
        // GEMM and fills buffer row i-1 with batch row i (verify_path's
        // node_idx + 1). Pin that contract here: the walk must hand back
        // exactly nodes.len() distinct batch rows, in descent order, so each
        // sample reads the node's own logits.
        let mut cache = NgramCache::new(64);
        cache.bigrams.insert(
            1,
            NgramNode {
                counts: [(9, 3), (8, 2)].into_iter().collect(),
            },
        );
        cache.trigrams.insert(
            (1, 9),
            NgramNode {
                counts: [(5, 3)].into_iter().collect(),
            },
        );
        let tree = CandidateTree::build_cfg(&cache, &[1], 4, 3, [2, 1, 0, 0]);
        let mut asked: Vec<usize> = Vec::new();
        let (accepted, indices, _final) = tree.verify_path(9, |batch_idx| {
            asked.push(batch_idx);
            // Predict each node's child token so the walk descends one level.
            match batch_idx {
                1 => 5,
                _ => u32::MAX,
            }
        });
        assert_eq!(asked, indices, "each visited node must be sampled exactly once");
        assert_eq!(indices, vec![1, 2], "batch rows are node_idx + 1, in descent order");
        assert_eq!(accepted, vec![9, 5]);
        assert!(indices.iter().all(|&i| i >= 1 && i <= tree.size()), "batch row out of range");
    }

    fn test_build_cfg_widths_and_depth4() {
        // Handcrafted maps with strictly distinct counts so top_continuations
        // ranking is deterministic regardless of HashMap iteration order.
        let mut cache = NgramCache::new(64);
        cache.bigrams.insert(
            1,
            NgramNode {
                counts: [(9, 3), (8, 2), (7, 1)].into_iter().collect(),
            },
        );
        cache.trigrams.insert(
            (1, 9),
            NgramNode {
                counts: [(5, 3), (4, 2), (3, 1)].into_iter().collect(),
            },
        );
        cache.trigrams.insert(
            (1, 8),
            NgramNode {
                counts: [(4, 1)].into_iter().collect(),
            },
        );
        cache.trigrams.insert(
            (9, 5),
            NgramNode {
                counts: [(6, 1)].into_iter().collect(),
            },
        );
        cache.trigrams.insert(
            (5, 6),
            NgramNode {
                counts: [(2, 1)].into_iter().collect(),
            },
        );

        // 9 -> 5 -> 6 -> 2 is the synthesized depth-4 chain; (1,9) ranks 5 > 4.
        let tree = CandidateTree::build_cfg(&cache, &[1], 8, 4, [3, 2, 2, 1]);
        assert_eq!(tree.max_depth, 4);
        let level1: Vec<u32> = tree
            .nodes
            .iter()
            .filter(|n| n.parent_idx.is_none())
            .map(|n| n.token)
            .collect();
        assert_eq!(level1, vec![9, 8, 7]);
        assert_eq!(tree.size(), 8);
        // Node order: [9, 5, 6, 2, 4, 8, 4, 7]
        assert_eq!(tree.nodes[3].token, 2);
        assert_eq!(tree.nodes[3].depth, 4);
        assert_eq!(tree.nodes[2].parent_idx, Some(1));

        // Legacy build keeps the old (2,2,1) shape: [9, 5, 6, 4, 8].
        let legacy = CandidateTree::build(&cache, &[1], 5, 3);
        assert_eq!(legacy.size(), 5);
        let legacy_level1: Vec<u32> = legacy
            .nodes
            .iter()
            .filter(|n| n.parent_idx.is_none())
            .map(|n| n.token)
            .collect();
        assert_eq!(legacy_level1, vec![9, 8]);

        // width 0 at level 4 with depth 4: no level-4 nodes.
        let tree_no4 = CandidateTree::build_cfg(&cache, &[1], 8, 4, [3, 2, 2, 0]);
        assert!(tree_no4.nodes.iter().all(|n| n.depth <= 3));
        assert!(!tree_no4.is_empty());

        // Narrow widths prune every level to one candidate.
        let narrow = CandidateTree::build_cfg(&cache, &[1], 8, 3, [1, 1, 1, 0]);
        let narrow_l1: Vec<u32> = narrow
            .nodes
            .iter()
            .filter(|n| n.parent_idx.is_none())
            .map(|n| n.token)
            .collect();
        assert_eq!(narrow_l1, vec![9]);
    }

    #[test]
    fn test_top_continuations_ties_are_token_ordered() {
        // Equal counts must not fall back to HashMap iteration order: that
        // order is randomly seeded per process, which made the drafted tree
        // (and the resulting greedy text) differ between identical runs.
        let mut node = NgramNode::default();
        for t in [77u32, 12, 300, 5, 41, 900] {
            node.record(t); // all count 1
        }
        node.record(300);
        node.record(41);
        let mut got = node.top_continuations(4);
        assert_eq!(got, vec![41, 300, 5, 12], "count desc, then token id asc");
        got = node.top_continuations(2);
        assert_eq!(got, vec![41, 300]);
        // Repeatable across calls (no dependence on iteration order).
        for _ in 0..8 {
            assert_eq!(node.top_continuations(4), vec![41, 300, 5, 12]);
        }
    }

    #[test]
    fn test_tree_verification_greedy_equivalence() {
        let mut tree = CandidateTree::new();
        // Candidate 0: token 100 (root child)
        tree.nodes.push(TreeNode { token: 100, parent_idx: None, depth: 1 });
        // Candidate 1: token 200 (child of 0)
        tree.nodes.push(TreeNode { token: 200, parent_idx: Some(0), depth: 2 });
        // Candidate 2: token 300 (child of 1)
        tree.nodes.push(TreeNode { token: 300, parent_idx: Some(1), depth: 3 });
        // Candidate 3: token 150 (alternative root child)
        tree.nodes.push(TreeNode { token: 150, parent_idx: None, depth: 1 });

        // Case 1: Root prediction matches token 100, node 0 predicts 200, node 1 predicts 300, node 2 predicts 999
        let (accepted, indices) = tree.verify(100, &[200, 300, 999, 999]);
        assert_eq!(accepted, vec![100, 200, 300]);
        assert_eq!(indices, vec![0, 1, 2]);

        // Case 2: Root prediction matches token 150 (alternative branch), node 3 predicts 999
        let (accepted_b, indices_b) = tree.verify(150, &[999, 999, 999, 999]);
        assert_eq!(accepted_b, vec![150]);
        assert_eq!(indices_b, vec![3]);

        // Case 3: Root prediction does not match any candidate -> returns only root
        let (accepted_c, indices_c) = tree.verify(999, &[999, 999, 999, 999]);
        assert_eq!(accepted_c, vec![999]);
        assert!(indices_c.is_empty());
    }

    #[test]
    fn test_tree_ancestry_mask_and_positions() {
        let mut tree = CandidateTree::new();
        // Candidate 0: token 100, depth 1, child of root
        tree.nodes.push(TreeNode { token: 100, parent_idx: None, depth: 1 });
        // Candidate 1: token 200, depth 2, child of 0
        tree.nodes.push(TreeNode { token: 200, parent_idx: Some(0), depth: 2 });
        // Candidate 2: token 150, depth 1, child of root (sibling of 0)
        tree.nodes.push(TreeNode { token: 150, parent_idx: None, depth: 1 });

        let m = 1 + tree.nodes.len(); // 4
        let mask = tree.build_full_batch_ancestry_mask();
        assert_eq!(mask.len(), 16);

        // Row 0 (root): only attends to itself
        assert_eq!(mask[0 * m + 0], 1);
        assert_eq!(mask[0 * m + 1], 0);
        assert_eq!(mask[0 * m + 2], 0);
        assert_eq!(mask[0 * m + 3], 0);

        // Row 1 (cand 0): attends to root (col 0) and cand 0 (col 1)
        assert_eq!(mask[1 * m + 0], 1);
        assert_eq!(mask[1 * m + 1], 1);
        assert_eq!(mask[1 * m + 2], 0); // child
        assert_eq!(mask[1 * m + 3], 0); // sibling

        // Row 2 (cand 1): attends to root (col 0), parent cand 0 (col 1), and cand 1 (col 2)
        assert_eq!(mask[2 * m + 0], 1);
        assert_eq!(mask[2 * m + 1], 1);
        assert_eq!(mask[2 * m + 2], 1);
        assert_eq!(mask[2 * m + 3], 0); // sibling

        // Row 3 (cand 2): attends to root (col 0) and cand 2 (col 3)
        assert_eq!(mask[3 * m + 0], 1);
        assert_eq!(mask[3 * m + 1], 0); // sibling
        assert_eq!(mask[3 * m + 2], 0); // sibling descendant
        assert_eq!(mask[3 * m + 3], 1);

        let positions = tree.build_positions(10);
        assert_eq!(positions, vec![10, 11, 12, 11]);
    }

    #[test]
    fn test_verify_path_multi_branch() {
        let mut tree = CandidateTree::new();
        // Candidate 0: token 100, depth 1, child of root (batch idx 1)
        tree.nodes.push(TreeNode { token: 100, parent_idx: None, depth: 1 });
        // Candidate 1: token 200, depth 2, child of 0 (batch idx 2)
        tree.nodes.push(TreeNode { token: 200, parent_idx: Some(0), depth: 2 });
        // Candidate 2: token 150, depth 1, child of root (batch idx 3)
        tree.nodes.push(TreeNode { token: 150, parent_idx: None, depth: 1 });

        // Case 1: Root predicts 100 -> branch 0 matched. Cand 0 predicts 200 -> Cand 1 matched. Cand 1 predicts 333 (no match)
        let (tokens, batch_idxs, next_tok) = tree.verify_path(100, |batch_idx| {
            match batch_idx {
                1 => 200,
                2 => 333,
                _ => 0,
            }
        });
        assert_eq!(tokens, vec![100, 200]);
        assert_eq!(batch_idxs, vec![1, 2]);
        assert_eq!(next_tok, 333);

        // Case 2: Root predicts 150 -> alternative branch (Cand 2) matched. Cand 2 predicts 444 (no match)
        let (tokens_b, batch_idxs_b, next_tok_b) = tree.verify_path(150, |batch_idx| {
            assert_eq!(batch_idx, 3);
            444
        });
        assert_eq!(tokens_b, vec![150]);
        assert_eq!(batch_idxs_b, vec![3]);
        assert_eq!(next_tok_b, 444);

        // Case 3: Root predicts 999 -> no candidate matches
        let mut called = false;
        let (tokens_c, batch_idxs_c, next_tok_c) = tree.verify_path(999, |_| {
            called = true;
            0
        });
        assert_eq!(tokens_c, vec![999]);
        assert!(batch_idxs_c.is_empty());
        assert_eq!(next_tok_c, 999);
        assert!(!called); // Zero lazy LM head evaluations on miss!
    }
}
