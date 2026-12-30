//! Zero-Trust Micro WebAssembly (WASI) Sandbox Engine (PLAN-PLUGIN-MCP Pillar 5)
//!
//! Provides deterministic, bounded, isolated linear-memory WASM execution for
//! native-speed plugins written in Rust, C, or Zig.
//!
//! Strict invariants:
//! 1. Hard binary size limit: standalone clean-room interpreter (small compiled footprint).
//! 2. Zero ambient I/O: no raw filesystem, no sockets, no subprocesses.
//! 3. Bounded memory: capped at max_memory_mb (default 32 MiB).
//! 4. Bounded fuel: instruction traps on infinite loops with typed E_TIMEOUT.
//! 5. Zero panics: errors map to typed WasmTrap (Result), never aborting the process.
//!
//! EXT-1 (2026-12-16): full MVP interpreter. Every slice access goes through
//! Reader; malformed LEB128, section lengths, imports and local indices are
//! rejected with WasmTrap::Malformed. Supports structured control flow
//! (block/loop/if-else/br/br_if/br_table/return/call), globals, active data
//! segments and i32/i64/f32/f64 arithmetic. Call recursion and block nesting
//! are bounded (MAX_CALL_DEPTH / MAX_BLOCK_DEPTH) and every instruction
//! consumes fuel.

use std::os::raw::c_int;
use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};

const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6d]; // \0asm
const WASM_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];
const PAGE_SIZE: usize = 65536; // 64 KiB per WASM page
const MAX_CALL_DEPTH: usize = 64;
const MAX_BLOCK_DEPTH: usize = 256;
const MAX_LOCALS: usize = 65536;
const MAX_MEMORY_MB_CAP: usize = 1024;
const LOAD_N: [u8; 14] = [4, 8, 4, 8, 1, 1, 2, 2, 1, 1, 2, 2, 4, 4];
const LOAD_SHIFT: [u8; 14] = [32, 0, 0, 0, 56, 0, 48, 0, 56, 0, 48, 0, 32, 0];
const STORE_N: [u8; 9] = [4, 8, 4, 8, 1, 2, 1, 2, 4];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasmTrap {
    Timeout(String),
    Oom(String),
    DivisionByZero,
    Overflow,
    OutOfBounds(usize, usize),
    Unreachable,
    InvalidOpcode(u8),
    FunctionNotFound(String),
    Malformed(String),
    Capability(String),
}

impl std::fmt::Display for WasmTrap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WasmTrap::Timeout(msg) => write!(f, "E_TIMEOUT: {msg}"),
            WasmTrap::Oom(msg) => write!(f, "E_OOM: {msg}"),
            WasmTrap::DivisionByZero => write!(f, "E_TOOL: div0"),
            WasmTrap::Overflow => write!(f, "E_TOOL: overflow"),
            WasmTrap::OutOfBounds(offset, size) => write!(f, "E_TOOL: oob {offset}+{size}"),
            WasmTrap::Unreachable => write!(f, "E_TOOL: unreachable"),
            WasmTrap::InvalidOpcode(op) => write!(f, "E_INVALID: op 0x{op:02x}"),
            WasmTrap::FunctionNotFound(name) => write!(f, "E_TOOL: export '{name}'"),
            WasmTrap::Malformed(msg) => write!(f, "E_INVALID: {msg}"),
            WasmTrap::Capability(msg) => write!(f, "E_CAPABILITY: {msg}"),
        }
    }
}

/// A typed runtime value. Wasm values are held as raw u64 words on the operand
/// stack; this enum restores the declared type when leaving the interpreter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WasmValue {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl WasmValue {
    pub fn as_i64(self) -> i64 {
        match self {
            WasmValue::I32(v) => v as i64,
            WasmValue::I64(v) => v,
            WasmValue::F32(v) => v as i64,
            WasmValue::F64(v) => v as i64,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WasmFuncType {
    pub params: Vec<u8>,
    pub results: Vec<u8>,
}

/// Precomputed control-flow boundary for a structured instruction (block,
/// loop or if). Populated by scan_blocks at parse time so runtime branches can
/// jump without re-scanning the instruction stream.
#[derive(Debug, Clone, Default)]
pub struct BlockInfo {
    pub pc: usize,
    pub end_pc: usize,
    pub else_pc: usize,
    pub arity: usize,
    pub is_loop: bool,
}

#[derive(Debug, Clone, Default)]
pub struct WasmGlobal {
    pub val_type: u8,
    pub mutable: bool,
    pub init: u64,
}

#[derive(Debug, Clone, Default)]
pub struct WasmData {
    pub offset: usize,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct WasmFunc {
    pub type_idx: usize,
    pub locals: Vec<(usize, u8)>, // (count, type)
    pub code: Vec<u8>,
    pub blocks: Vec<BlockInfo>, // block boundaries in pc order
}

#[derive(Debug, Clone, Default)]
pub struct WasmModule {
    pub types: Vec<WasmFuncType>,
    pub functions: Vec<WasmFunc>,
    pub(super) exports: Vec<(String, usize)>, // name -> func_idx
    pub(super) initial_pages: usize,
    pub max_pages: usize,
    pub globals: Vec<WasmGlobal>,
    pub data: Vec<WasmData>,
}

// ── Bounds-checked byte reader ──────────────────────────────────────────────

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader { data, pos: 0 }
    }

    fn at(data: &'a [u8], pos: usize) -> Self {
        Reader { data, pos }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_byte(&mut self) -> Result<u8, WasmTrap> {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                Ok(b)
            }
            None => Err(WasmTrap::Malformed("eof".into())),
        }
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], WasmTrap> {
        let end = self.pos.checked_add(len).ok_or_else(|| WasmTrap::Malformed("len".into()))?;
        match self.data.get(self.pos..end) {
            Some(s) => {
                self.pos = end;
                Ok(s)
            }
            None => Err(WasmTrap::Malformed("eof".into())),
        }
    }

    fn read_u32(&mut self) -> Result<u32, WasmTrap> {
        let mut result: u32 = 0;
        let mut shift: u32 = 0;
        loop {
            let byte = self.read_byte()?;
            if shift == 28 && (byte & 0xf0) != 0 {
                return Err(WasmTrap::Malformed("leb big".into()));
            }
            result |= ((byte & 0x7f) as u32) << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift > 28 {
                return Err(WasmTrap::Malformed("leb long".into()));
            }
        }
    }

    fn read_i32(&mut self) -> Result<i32, WasmTrap> {
        let mut result: i32 = 0;
        let mut shift: u32 = 0;
        loop {
            let byte = self.read_byte()?;
            result |= ((byte & 0x7f) as i32).wrapping_shl(shift);
            shift += 7;
            if byte & 0x80 == 0 {
                if shift < 32 && (byte & 0x40) != 0 {
                    result |= !0i32 << shift;
                }
                return Ok(result);
            }
            if shift >= 35 {
                return Err(WasmTrap::Malformed("leb long".into()));
            }
        }
    }

    fn read_i64(&mut self) -> Result<i64, WasmTrap> {
        let mut result: i64 = 0;
        let mut shift: u32 = 0;
        loop {
            let byte = self.read_byte()?;
            result |= ((byte & 0x7f) as i64).wrapping_shl(shift);
            shift += 7;
            if byte & 0x80 == 0 {
                if shift < 64 && (byte & 0x40) != 0 {
                    result |= !0i64 << shift;
                }
                return Ok(result);
            }
            if shift >= 70 {
                return Err(WasmTrap::Malformed("leb long".into()));
            }
        }
    }

    fn read_f32(&mut self) -> Result<f32, WasmTrap> {
        let s = self.read_slice(4)?;
        let mut a = [0u8; 4];
        a.copy_from_slice(s);
        Ok(f32::from_le_bytes(a))
    }

    fn read_f64(&mut self) -> Result<f64, WasmTrap> {
        let s = self.read_slice(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(f64::from_le_bytes(a))
    }
}

fn is_valtype(b: u8) -> bool {
    matches!(b, 0x7f | 0x7e | 0x7d | 0x7c)
}

fn read_name(r: &mut Reader) -> Result<String, WasmTrap> {
    let n = r.read_u32()? as usize;
    let bytes = r.read_slice(n)?;
    std::str::from_utf8(bytes)
        .map(|s| s.to_string())
        .map_err(|_| WasmTrap::Malformed("name utf8".into()))
}

fn read_block_type(r: &mut Reader) -> Result<usize, WasmTrap> {
    let b = r.read_byte()?;
    match b {
        0x40 => Ok(0),
        0x7f | 0x7e | 0x7d | 0x7c => Ok(1),
        _ => Err(WasmTrap::Malformed("block type".into())),
    }
}

/// Reads a constant initializer expression (constant opcode plus the trailing end).
fn read_const_expr(r: &mut Reader, globals: &[WasmGlobal]) -> Result<u64, WasmTrap> {
    let op = r.read_byte()?;
    let v = match op {
        0x41 => (r.read_i32()? as i64) as u64,
        0x42 => r.read_i64()? as u64,
        0x43 => r.read_f32()?.to_bits() as u64,
        0x44 => r.read_f64()?.to_bits(),
        0x23 => {
            let idx = r.read_u32()? as usize;
            match globals.get(idx) {
                Some(g) if !g.mutable => g.init,
                _ => return Err(WasmTrap::Malformed("ginit".into())),
            }
        }
        _ => return Err(WasmTrap::Malformed("const".into())),
    };
    if r.read_byte()? != 0x0b {
        return Err(WasmTrap::Malformed("const end".into()));
    }
    Ok(v)
}

// ── Module Parser & Validator ───────────────────────────────────────────────

impl WasmModule {
    pub fn parse(bytes: &[u8]) -> Result<Self, WasmTrap> {
        if bytes.len() > super::wasm_engine::MAX_MODULE_BYTES {
            return Err(WasmTrap::Malformed("WASM module exceeds 4 MiB".into()));
        }
        if bytes.len() < 8 {
            return Err(WasmTrap::Malformed("header".into()));
        }
        if bytes[..4] != WASM_MAGIC || bytes[4..8] != WASM_VERSION {
            return Err(WasmTrap::Malformed("magic".into()));
        }

        let mut module = WasmModule::default();
        let mut offset = 8usize;
        let mut memory_seen = false;
        let mut last_section = 0;
        let mut export_names = std::collections::HashSet::new();

        while offset < bytes.len() {
            let section_id = bytes[offset];
            offset += 1;
            if section_id != 0 {
                if section_id <= last_section || section_id > 11 {
                    return Err(WasmTrap::Malformed(format!("unexpected section {section_id}")));
                }
                last_section = section_id;
            }
            let mut lr = Reader::at(bytes, offset);
            let section_len = lr.read_u32()? as usize;
            offset = lr.pos;
            let end = match offset.checked_add(section_len) {
                Some(e) if e <= bytes.len() => e,
                _ => return Err(WasmTrap::Malformed("section".into())),
            };
            let mut sr = Reader::new(&bytes[offset..end]);
            match section_id {
                0 => {} // custom sections are opaque and ignored
                1 => {
                    let count = sr.read_u32()? as usize;
                    for _ in 0..count {
                        let form = sr.read_byte()?;
                        if form != 0x60 {
                            return Err(WasmTrap::Malformed("functype".into()));
                        }
                        let np = sr.read_u32()? as usize;
                        let mut params = Vec::new();
                        for _ in 0..np {
                            let t = sr.read_byte()?;
                            if !is_valtype(t) {
                                return Err(WasmTrap::Malformed("ptype".into()));
                            }
                            params.push(t);
                        }
                        let nr = sr.read_u32()? as usize;
                        if nr > 1 {
                            return Err(WasmTrap::Malformed("results".into()));
                        }
                        let mut results = Vec::new();
                        for _ in 0..nr {
                            let t = sr.read_byte()?;
                            if !is_valtype(t) {
                                return Err(WasmTrap::Malformed("rtype".into()));
                            }
                            results.push(t);
                        }
                        module.types.push(WasmFuncType { params, results });
                    }
                }
                2 => {
                    let count = sr.read_u32()?;
                    if count != 0 {
                        return Err(WasmTrap::Malformed("imports".into()));
                    }
                }
                3 => {
                    let count = sr.read_u32()? as usize;
                    for _ in 0..count {
                        let type_idx = sr.read_u32()? as usize;
                        module.functions.push(WasmFunc { type_idx, ..Default::default() });
                    }
                }
                4 => {
                    let count = sr.read_u32()?;
                    if count != 0 {
                        return Err(WasmTrap::Malformed("tables".into()));
                    }
                }
                5 => {
                    if memory_seen {
                        return Err(WasmTrap::Malformed("dup mem".into()));
                    }
                    let count = sr.read_u32()? as usize;
                    if count > 1 {
                        return Err(WasmTrap::Malformed("multi mem".into()));
                    }
                    if count == 1 {
                        memory_seen = true;
                        let flags = sr.read_byte()?;
                        if flags > 1 {
                            return Err(WasmTrap::Malformed("mem lim".into()));
                        }
                        let initial = sr.read_u32()? as usize;
                        if initial > 65536 {
                            return Err(WasmTrap::Malformed("mem init".into()));
                        }
                        let max = if flags & 1 != 0 { sr.read_u32()? as usize } else { 65536 };
                        if max > 65536 || max < initial {
                            return Err(WasmTrap::Malformed("mem max".into()));
                        }
                        module.initial_pages = initial;
                        module.max_pages = max;
                    }
                }
                6 => {
                    let count = sr.read_u32()? as usize;
                    for _ in 0..count {
                        let val_type = sr.read_byte()?;
                        if !is_valtype(val_type) {
                            return Err(WasmTrap::Malformed("gtype".into()));
                        }
                        let mutability = sr.read_byte()?;
                        if mutability > 1 {
                            return Err(WasmTrap::Malformed("gmut".into()));
                        }
                        let init = read_const_expr(&mut sr, &module.globals)?;
                        module.globals.push(WasmGlobal { val_type, mutable: mutability == 1, init });
                    }
                }
                7 => {
                    let count = sr.read_u32()? as usize;
                    for _ in 0..count {
                        let name = read_name(&mut sr)?;
                        if !export_names.insert(name.clone()) {
                            return Err(WasmTrap::Malformed("duplicate WASM export".into()));
                        }
                        let kind = sr.read_byte()?;
                        let idx = sr.read_u32()? as usize;
                        match kind {
                            0x00 => {
                                module.exports.push((name, idx));
                            }
                            0x02 if memory_seen && idx == 0 => {}
                            0x03 if idx < module.globals.len() => {}
                            _ => return Err(WasmTrap::Malformed("ekind".into())),
                        }
                    }
                }
                8 => {
                    return Err(WasmTrap::Capability("WASM start functions are disabled".into()));
                }
                9 => {
                    let count = sr.read_u32()?;
                    if count != 0 {
                        return Err(WasmTrap::Malformed("elements".into()));
                    }
                }
                10 => {
                    let count = sr.read_u32()? as usize;
                    if count != module.functions.len() {
                        return Err(WasmTrap::Malformed("code cnt".into()));
                    }
                    for i in 0..count {
                        let size = sr.read_u32()? as usize;
                        let body = sr.read_slice(size)?;
                        let mut br = Reader::new(body);
                        let decl_count = br.read_u32()? as usize;
                        let mut locals: Vec<(usize, u8)> = Vec::new();
                        let mut total = 0usize;
                        for _ in 0..decl_count {
                            let n = br.read_u32()? as usize;
                            let t = br.read_byte()?;
                            if !is_valtype(t) {
                                return Err(WasmTrap::Malformed("ltype".into()));
                            }
                            total = total.checked_add(n).ok_or_else(|| WasmTrap::Malformed("locals".into()))?;
                            if total > MAX_LOCALS {
                                return Err(WasmTrap::Malformed("locals".into()));
                            }
                            locals.push((n, t));
                        }
                        if br.remaining() == 0 {
                            return Err(WasmTrap::Malformed("empty".into()));
                        }
                        module.functions[i].locals = locals;
                        module.functions[i].code = br.data[br.pos..].to_vec();
                    }
                }
                11 => {
                    let count = sr.read_u32()? as usize;
                    for _ in 0..count {
                        let mem_idx = sr.read_u32()?;
                        if !memory_seen || mem_idx != 0 {
                            return Err(WasmTrap::Malformed("memory".into()));
                        }
                        let offset_value = read_const_expr(&mut sr, &module.globals)?;
                        let offset_i32 = offset_value as i32;
                        if offset_i32 < 0 {
                            return Err(WasmTrap::Malformed("data off".into()));
                        }
                        let n = sr.read_u32()? as usize;
                        let data_bytes = sr.read_slice(n)?.to_vec();
                        module.data.push(WasmData { offset: offset_i32 as usize, bytes: data_bytes });
                    }
                }
                _ => return Err(WasmTrap::Malformed(format!("section {section_id}"))),
            }
            if section_id != 0 && sr.remaining() != 0 {
                return Err(WasmTrap::Malformed(format!("sec extra {section_id}")));
            }
            offset = end;
        }

        let n_funcs = module.functions.len();
        let n_globals = module.globals.len();
        for i in 0..n_funcs {
            let type_idx = module.functions[i].type_idx;
            let n_params = match module.types.get(type_idx) {
                Some(t) => t.params.len(),
                None => return Err(WasmTrap::Malformed("tidx".into())),
            };
            if module.functions[i].code.is_empty() {
                return Err(WasmTrap::Malformed("nobody".into()));
            }
            let mut n_locals = n_params;
            for &(count, _) in &module.functions[i].locals {
                n_locals = n_locals.checked_add(count).ok_or_else(|| WasmTrap::Malformed("locals".into()))?;
            }
            if n_locals > MAX_LOCALS {
                return Err(WasmTrap::Malformed("locals".into()));
            }
            let blocks = scan_blocks(&module.functions[i].code, n_funcs, n_globals, n_locals)?;
            module.functions[i].blocks = blocks;
        }
        for (name, idx) in &module.exports {
            if *idx >= n_funcs {
                return Err(WasmTrap::Malformed(format!("export '{name}'")));
            }
        }
        Ok(module)
    }

    pub fn export_names(&self) -> impl Iterator<Item = &str> {
        self.exports.iter().map(|(name, _)| name.as_str())
    }

    /// Parameter value types of an exported function (empty if unknown).
    pub fn export_param_types(&self, name: &str) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(&(_, idx)) = self.exports.iter().find(|(n, _)| n == name) {
            if let Some(f) = self.functions.get(idx) {
                if let Some(t) = self.types.get(f.type_idx) {
                    out = t.params.clone();
                }
            }
        }
        out
    }
}

/// One pass over a function body: validates opcodes/immediates and records
/// where each block/loop/if ends (and where an if's else sits).
fn scan_blocks(
    code: &[u8],
    n_funcs: usize,
    n_globals: usize,
    n_locals: usize,
) -> Result<Vec<BlockInfo>, WasmTrap> {
    let mut r = Reader::new(code);
    let mut open: Vec<(usize, u8)> = Vec::new();
    let mut blocks: Vec<BlockInfo> = Vec::new();
    loop {
        if r.remaining() == 0 {
            return Err(WasmTrap::Malformed("no end".into()));
        }
        let pc = r.pos;
        let op = r.read_byte()?;
        match op {
            0x02 | 0x03 | 0x04 => {
                let arity = read_block_type(&mut r)?;
                if open.len() >= MAX_BLOCK_DEPTH {
                    return Err(WasmTrap::Malformed("nesting".into()));
                }
                blocks.push(BlockInfo { pc, end_pc: 0, else_pc: usize::MAX, arity, is_loop: op == 0x03 });
                open.push((blocks.len() - 1, op));
            }
            0x05 => {
                let (ix, top_op) = match open.last() {
                    Some(&v) => v,
                    None => return Err(WasmTrap::Malformed("else".into())),
                };
                if top_op != 0x04 {
                    return Err(WasmTrap::Malformed("else".into()));
                }
                if blocks[ix].else_pc != usize::MAX {
                    return Err(WasmTrap::Malformed("dup else".into()));
                }
                blocks[ix].else_pc = pc;
            }
            0x0b => match open.pop() {
                Some((ix, _)) => blocks[ix].end_pc = pc,
                None => {
                    if r.remaining() != 0 {
                        return Err(WasmTrap::Malformed("trailing".into()));
                    }
                    return Ok(blocks);
                }
            },
            0x0f => {}
            0x0c | 0x0d => {
                let depth = r.read_u32()? as usize;
                if depth > open.len() {
                    return Err(WasmTrap::Malformed("br depth".into()));
                }
            }
            0x0e => {
                let count = r.read_u32()? as usize;
                for _ in 0..count {
                    let depth = r.read_u32()? as usize;
                    if depth > open.len() {
                        return Err(WasmTrap::Malformed("br_table".into()));
                    }
                }
                let depth = r.read_u32()? as usize;
                if depth > open.len() {
                    return Err(WasmTrap::Malformed("br_table".into()));
                }
            }
            0x10 => {
                let idx = r.read_u32()? as usize;
                if idx >= n_funcs {
                    return Err(WasmTrap::Malformed("call target".into()));
                }
            }
            0x11 => return Err(WasmTrap::Malformed("call_indirect".into())),
            0x1a | 0x1b => {}
            0x1c => {
                let n = r.read_u32()? as usize;
                for _ in 0..n {
                    let t = r.read_byte()?;
                    if !is_valtype(t) {
                        return Err(WasmTrap::Malformed("select".into()));
                    }
                }
            }
            0x20..=0x22 => {
                let idx = r.read_u32()? as usize;
                if idx >= n_locals {
                    return Err(WasmTrap::Malformed("lidx".into()));
                }
            }
            0x23 | 0x24 => {
                let idx = r.read_u32()? as usize;
                if idx >= n_globals {
                    return Err(WasmTrap::Malformed("gidx".into()));
                }
            }
            0x28..=0x3e => {
                let _align = r.read_u32()?;
                let _offset = r.read_u32()?;
            }
            0x3f | 0x40 => {
                let mem = r.read_u32()?;
                if mem != 0 {
                    return Err(WasmTrap::Malformed("mem idx".into()));
                }
            }
            0x41 => {
                let _ = r.read_i32()?;
            }
            0x42 => {
                let _ = r.read_i64()?;
            }
            0x43 => {
                let _ = r.read_slice(4)?;
            }
            0x44 => {
                let _ = r.read_slice(8)?;
            }
            0x00 | 0x01 | 0x45..=0xc4 => {}
            _ => return Err(WasmTrap::InvalidOpcode(op)),
        }
    }
}


// ── Interpreter Runtime ─────────────────────────────────────────────────────

struct Frame {
    base: usize,
    arity: usize,
    end_pc: usize,
    start_pc: usize,
    is_loop: bool,
}

struct Vm<'a> {
    module: &'a WasmModule,
    fuel: u64,
    memory: Vec<u8>,
    max_pages: usize,
    globals: Vec<u64>,
}

fn pop(stack: &mut Vec<u64>) -> Result<u64, WasmTrap> {
    stack.pop().ok_or_else(|| WasmTrap::Malformed("stack".into()))
}

fn push_i32(stack: &mut Vec<u64>, v: i32) {
    stack.push(v as i64 as u64);
}

fn function_result(stack: &[u64], n_results: usize) -> Result<u64, WasmTrap> {
    if n_results == 0 {
        return Ok(0);
    }
    stack
        .last()
        .copied()
        .ok_or_else(|| WasmTrap::Malformed("stack".into()))
}

fn normalize_results(stack: &mut Vec<u64>, base: usize, arity: usize) -> Result<(), WasmTrap> {
    if stack.len() < base + arity {
        return Err(WasmTrap::Malformed("stack".into()));
    }
    let from = stack.len() - arity;
    let vals: Vec<u64> = stack[from..].to_vec();
    stack.truncate(base);
    stack.extend(vals);
    Ok(())
}

/// Applies a branch to label depth: keeps only the target label's values and
/// returns where execution resumes (None means branch out of the function).
fn do_branch(ctrl: &mut Vec<Frame>, stack: &mut Vec<u64>, depth: usize, n_results: usize) -> Result<Option<usize>, WasmTrap> {
    if depth == ctrl.len() {
        function_result(stack, n_results)?;
        return Ok(None);
    }
    if depth > ctrl.len() {
        return Err(WasmTrap::Malformed("br depth".into()));
    }
    let ti = ctrl.len() - 1 - depth;
    let arity = if ctrl[ti].is_loop { 0 } else { ctrl[ti].arity };
    let base = ctrl[ti].base;
    if stack.len() < base + arity {
        return Err(WasmTrap::Malformed("stack".into()));
    }
    let from = stack.len() - arity;
    let vals: Vec<u64> = stack[from..].to_vec();
    stack.truncate(base);
    stack.extend(vals);
    ctrl.truncate(ti + 1);
    let f = &ctrl[ti];
    if f.is_loop {
        Ok(Some(f.start_pc))
    } else {
        Ok(Some(f.end_pc))
    }
}

fn mem_addr(base: u64, offset: u32, n: usize, len: usize) -> Result<usize, WasmTrap> {
    let base = base as u32 as usize;
    let addr = base.checked_add(offset as usize).ok_or(WasmTrap::OutOfBounds(base, n))?;
    let end = addr.checked_add(n).ok_or(WasmTrap::OutOfBounds(addr, n))?;
    if end > len {
        return Err(WasmTrap::OutOfBounds(addr, n));
    }
    Ok(addr)
}

fn load_mem(stack: &mut Vec<u64>, mem: &[u8], offset: u32, n: usize) -> Result<u64, WasmTrap> {
    let base = pop(stack)?;
    let addr = mem_addr(base, offset, n, mem.len())?;
    let bytes = mem.get(addr..addr + n).ok_or(WasmTrap::OutOfBounds(addr, n))?;
    let mut buf = [0u8; 8];
    buf[..n].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(buf))
}

fn store_mem(stack: &mut Vec<u64>, mem: &mut [u8], offset: u32, n: usize) -> Result<(), WasmTrap> {
    let value = pop(stack)?;
    let base = pop(stack)?;
    let addr = mem_addr(base, offset, n, mem.len())?;
    let bytes = mem.get_mut(addr..addr + n).ok_or(WasmTrap::OutOfBounds(addr, n))?;
    bytes.copy_from_slice(&value.to_le_bytes()[..n]);
    Ok(())
}

// ── Numeric operations ───────────────────────────────────────────────────────

fn cmp_i32(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    if op == 0x45 {
        let a = pop(stack)? as i32;
        push_i32(stack, (a == 0) as i32);
        return Ok(());
    }
    let b = pop(stack)? as i32;
    let a = pop(stack)? as i32;
    let r = match op {
        0x46 => a == b,
        0x47 => a != b,
        0x48 => a < b,
        0x49 => (a as u32) < (b as u32),
        0x4a => a > b,
        0x4b => (a as u32) > (b as u32),
        0x4c => a <= b,
        0x4d => (a as u32) <= (b as u32),
        0x4e => a >= b,
        _ => (a as u32) >= (b as u32),
    };
    push_i32(stack, r as i32);
    Ok(())
}

fn cmp_i64(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    if op == 0x50 {
        let a = pop(stack)? as i64;
        push_i32(stack, (a == 0) as i32);
        return Ok(());
    }
    let b = pop(stack)? as i64;
    let a = pop(stack)? as i64;
    let r = match op {
        0x51 => a == b,
        0x52 => a != b,
        0x53 => a < b,
        0x54 => (a as u64) < (b as u64),
        0x55 => a > b,
        0x56 => (a as u64) > (b as u64),
        0x57 => a <= b,
        0x58 => (a as u64) <= (b as u64),
        0x59 => a >= b,
        _ => (a as u64) >= (b as u64),
    };
    push_i32(stack, r as i32);
    Ok(())
}

fn cmp_f32(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    let b = f32::from_bits(pop(stack)? as u32);
    let a = f32::from_bits(pop(stack)? as u32);
    let r = match op {
        0x5b => a == b,
        0x5c => a != b,
        0x5d => a < b,
        0x5e => a > b,
        0x5f => a <= b,
        _ => a >= b,
    };
    push_i32(stack, r as i32);
    Ok(())
}

fn cmp_f64(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    let b = f64::from_bits(pop(stack)?);
    let a = f64::from_bits(pop(stack)?);
    let r = match op {
        0x61 => a == b,
        0x62 => a != b,
        0x63 => a < b,
        0x64 => a > b,
        0x65 => a <= b,
        _ => a >= b,
    };
    push_i32(stack, r as i32);
    Ok(())
}

fn arith_i32(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    if op <= 0x69 {
        let a = pop(stack)? as i32;
        let r = match op {
            0x67 => a.leading_zeros() as i32,
            0x68 => a.trailing_zeros() as i32,
            _ => a.count_ones() as i32,
        };
        push_i32(stack, r);
        return Ok(());
    }
    let b = pop(stack)? as i32;
    let a = pop(stack)? as i32;
    let r = match op {
        0x6a => a.wrapping_add(b),
        0x6b => a.wrapping_sub(b),
        0x6c => a.wrapping_mul(b),
        0x6d => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            if a == i32::MIN && b == -1 {
                return Err(WasmTrap::Overflow);
            }
            a.wrapping_div(b)
        }
        0x6e => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            ((a as u32) / (b as u32)) as i32
        }
        0x6f => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            if a == i32::MIN && b == -1 {
                0
            } else {
                a.wrapping_rem(b)
            }
        }
        0x70 => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            ((a as u32) % (b as u32)) as i32
        }
        0x71 => a & b,
        0x72 => a | b,
        0x73 => a ^ b,
        0x74 => a.wrapping_shl(b as u32),
        0x75 => a.wrapping_shr(b as u32),
        0x76 => (a as u32).wrapping_shr(b as u32) as i32,
        0x77 => a.rotate_left((b as u32) & 31),
        _ => a.rotate_right((b as u32) & 31),
    };
    push_i32(stack, r);
    Ok(())
}

fn arith_i64(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    if op <= 0x7b {
        let a = pop(stack)? as i64;
        let r = match op {
            0x79 => a.leading_zeros() as i64,
            0x7a => a.trailing_zeros() as i64,
            _ => a.count_ones() as i64,
        };
        stack.push(r as u64);
        return Ok(());
    }
    let b = pop(stack)? as i64;
    let a = pop(stack)? as i64;
    let r = match op {
        0x7c => a.wrapping_add(b),
        0x7d => a.wrapping_sub(b),
        0x7e => a.wrapping_mul(b),
        0x7f => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            if a == i64::MIN && b == -1 {
                return Err(WasmTrap::Overflow);
            }
            a.wrapping_div(b)
        }
        0x80 => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            ((a as u64) / (b as u64)) as i64
        }
        0x81 => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            if a == i64::MIN && b == -1 {
                0
            } else {
                a.wrapping_rem(b)
            }
        }
        0x82 => {
            if b == 0 {
                return Err(WasmTrap::DivisionByZero);
            }
            ((a as u64) % (b as u64)) as i64
        }
        0x83 => a & b,
        0x84 => a | b,
        0x85 => a ^ b,
        0x86 => a.wrapping_shl(b as u32),
        0x87 => a.wrapping_shr(b as u32),
        0x88 => (a as u64).wrapping_shr(b as u32) as i64,
        0x89 => a.rotate_left((b as u32) & 63),
        _ => a.rotate_right((b as u32) & 63),
    };
    stack.push(r as u64);
    Ok(())
}

fn fmin32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

fn fmax32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() { 0.0 } else { -0.0 };
    }
    if a > b { a } else { b }
}

fn fmin64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if a < b { a } else { b }
}

fn fmax64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() { 0.0 } else { -0.0 };
    }
    if a > b { a } else { b }
}

fn arith_f32(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    if op <= 0x91 {
        let a = f32::from_bits(pop(stack)? as u32);
        let r = match op {
            0x8b => a.abs(),
            0x8c => -a,
            0x8d => a.ceil(),
            0x8e => a.floor(),
            0x8f => a.trunc(),
            0x90 => a.round_ties_even(),
            _ => a.sqrt(),
        };
        stack.push(r.to_bits() as u64);
        return Ok(());
    }
    let b = f32::from_bits(pop(stack)? as u32);
    let a = f32::from_bits(pop(stack)? as u32);
    let r = match op {
        0x92 => a + b,
        0x93 => a - b,
        0x94 => a * b,
        0x95 => a / b,
        0x96 => fmin32(a, b),
        0x97 => fmax32(a, b),
        _ => a.copysign(b),
    };
    stack.push(r.to_bits() as u64);
    Ok(())
}

fn arith_f64(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    if op <= 0x9f {
        let a = f64::from_bits(pop(stack)?);
        let r = match op {
            0x99 => a.abs(),
            0x9a => -a,
            0x9b => a.ceil(),
            0x9c => a.floor(),
            0x9d => a.trunc(),
            0x9e => a.round_ties_even(),
            _ => a.sqrt(),
        };
        stack.push(r.to_bits());
        return Ok(());
    }
    let b = f64::from_bits(pop(stack)?);
    let a = f64::from_bits(pop(stack)?);
    let r = match op {
        0xa0 => a + b,
        0xa1 => a - b,
        0xa2 => a * b,
        0xa3 => a / b,
        0xa4 => fmin64(a, b),
        0xa5 => fmax64(a, b),
        _ => a.copysign(b),
    };
    stack.push(r.to_bits());
    Ok(())
}

fn trunc_i32(v: f64, signed: bool) -> Result<i32, WasmTrap> {
    if v.is_nan() || v.is_infinite() {
        return Err(WasmTrap::Overflow);
    }
    let t = v.trunc();
    if signed {
        if !(-2147483648.0..=2147483647.0).contains(&t) {
            return Err(WasmTrap::Overflow);
        }
        Ok(t as i32)
    } else {
        if !(0.0..=4294967295.0).contains(&t) {
            return Err(WasmTrap::Overflow);
        }
        Ok(t as u32 as i32)
    }
}

fn trunc_i64(v: f64, signed: bool) -> Result<i64, WasmTrap> {
    if v.is_nan() || v.is_infinite() {
        return Err(WasmTrap::Overflow);
    }
    let t = v.trunc();
    if signed {
        if t < -9223372036854775808.0 || t >= 9223372036854775808.0 {
            return Err(WasmTrap::Overflow);
        }
        Ok(t as i64)
    } else {
        if t < 0.0 || t >= 18446744073709551616.0 {
            return Err(WasmTrap::Overflow);
        }
        Ok(t as u64 as i64)
    }
}

fn convert(op: u8, stack: &mut Vec<u64>) -> Result<(), WasmTrap> {
    match op {
        0xa7 => {
            let v = pop(stack)? as i64;
            push_i32(stack, v as i32);
        }
        0xa8 => {
            let v = f32::from_bits(pop(stack)? as u32) as f64;
            push_i32(stack, trunc_i32(v, true)?);
        }
        0xa9 => {
            let v = f32::from_bits(pop(stack)? as u32) as f64;
            push_i32(stack, trunc_i32(v, false)?);
        }
        0xaa => {
            let v = f64::from_bits(pop(stack)?);
            push_i32(stack, trunc_i32(v, true)?);
        }
        0xab => {
            let v = f64::from_bits(pop(stack)?);
            push_i32(stack, trunc_i32(v, false)?);
        }
        0xac => {
            let v = pop(stack)? as i32 as i64;
            stack.push(v as u64);
        }
        0xad => {
            let v = pop(stack)? as u32 as i64;
            stack.push(v as u64);
        }
        0xae => {
            let v = f32::from_bits(pop(stack)? as u32) as f64;
            stack.push(trunc_i64(v, true)? as u64);
        }
        0xaf => {
            let v = f32::from_bits(pop(stack)? as u32) as f64;
            stack.push(trunc_i64(v, false)? as u64);
        }
        0xb0 => {
            let v = f64::from_bits(pop(stack)?);
            stack.push(trunc_i64(v, true)? as u64);
        }
        0xb1 => {
            let v = f64::from_bits(pop(stack)?);
            stack.push(trunc_i64(v, false)? as u64);
        }
        0xb2 => {
            let v = pop(stack)? as i32 as f32;
            stack.push(v.to_bits() as u64);
        }
        0xb3 => {
            let v = pop(stack)? as u32 as f32;
            stack.push(v.to_bits() as u64);
        }
        0xb4 => {
            let v = pop(stack)? as i64 as f32;
            stack.push(v.to_bits() as u64);
        }
        0xb5 => {
            let v = pop(stack)? as u64 as f32;
            stack.push(v.to_bits() as u64);
        }
        0xb6 => {
            let v = f64::from_bits(pop(stack)?) as f32;
            stack.push(v.to_bits() as u64);
        }
        0xb7 => {
            let v = pop(stack)? as i32 as f64;
            stack.push(v.to_bits());
        }
        0xb8 => {
            let v = pop(stack)? as u32 as f64;
            stack.push(v.to_bits());
        }
        0xb9 => {
            let v = pop(stack)? as i64 as f64;
            stack.push(v.to_bits());
        }
        0xba => {
            let v = pop(stack)? as u64 as f64;
            stack.push(v.to_bits());
        }
        0xbb => {
            let v = f32::from_bits(pop(stack)? as u32) as f64;
            stack.push(v.to_bits());
        }
        0xbc => {
            let v = pop(stack)? as i32;
            stack.push(v as u32 as u64);
        }
        0xbd => {
            let v = pop(stack)?;
            stack.push(v);
        }
        0xbe => {
            let v = pop(stack)? as u32;
            stack.push(v as u64);
        }
        0xbf => {
            let v = pop(stack)?;
            stack.push(v);
        }
        0xc0 => {
            let v = (pop(stack)? as i32 as i8) as i32;
            push_i32(stack, v);
        }
        0xc1 => {
            let v = (pop(stack)? as i32 as i16) as i32;
            push_i32(stack, v);
        }
        0xc2 => {
            let v = (pop(stack)? as i8) as i64;
            stack.push(v as u64);
        }
        0xc3 => {
            let v = (pop(stack)? as i16) as i64;
            stack.push(v as u64);
        }
        _ => {
            let v = (pop(stack)? as i32) as i64;
            stack.push(v as u64);
        }
    }
    Ok(())
}


// ── Bounded interpreter ─────────────────────────────────────────────────────

impl<'a> Vm<'a> {
    fn charge(&mut self) -> Result<(), WasmTrap> {
        if self.fuel == 0 {
            return Err(WasmTrap::Timeout("fuel".into()));
        }
        self.fuel -= 1;
        Ok(())
    }

    fn call(&mut self, func_idx: usize, args: &[u64], depth: usize) -> Result<u64, WasmTrap> {
        if depth > MAX_CALL_DEPTH {
            return Err(WasmTrap::Oom(format!("call depth")));
        }
        let module = self.module;
        let func = &module.functions[func_idx];
        let ty = &module.types[func.type_idx];
        let n_params = ty.params.len();
        let n_results = ty.results.len();
        if args.len() < n_params {
            return Err(WasmTrap::Malformed("args".into()));
        }
        let mut locals: Vec<u64> = args[..n_params].to_vec();
        for &(count, _ty) in &func.locals {
            if count > MAX_LOCALS.saturating_sub(locals.len()) {
                return Err(WasmTrap::Malformed("locals".into()));
            }
            locals.resize(locals.len() + count, 0);
        }
        let code = func.code.as_slice();
        let blocks = &func.blocks;
        let mut stack: Vec<u64> = Vec::new();
        let mut ctrl: Vec<Frame> = Vec::new();
        let mut pc: usize = 0;

        loop {
            self.charge()?;
            let at = pc;
            let op = match code.get(pc) {
                Some(&b) => b,
                None => return Err(WasmTrap::Malformed("ip".into())),
            };
            pc += 1;

            match op {
                0x00 => return Err(WasmTrap::Unreachable),
                0x01 => {}
                0x02 | 0x03 | 0x04 => {
                    let mut r = Reader::at(code, pc);
                    let _ = read_block_type(&mut r)?;
                    pc = r.pos;
                    let info = blocks
                        .iter()
                        .find(|b| b.pc == at)
                        .ok_or_else(|| WasmTrap::Malformed("block pc".into()))?;
                    let mut frame = Frame {
                        base: stack.len(),
                        arity: info.arity,
                        end_pc: info.end_pc,
                        start_pc: pc,
                        is_loop: op == 0x03,
                    };
                    if op == 0x04 {
                        let cond = pop(&mut stack)? as i32;
                        frame.base = stack.len();
                        if cond != 0 {
                            ctrl.push(frame);
                        } else if info.else_pc != usize::MAX {
                            ctrl.push(frame);
                            pc = info.else_pc + 1;
                        } else {
                            pc = info.end_pc + 1;
                        }
                    } else {
                        ctrl.push(frame);
                    }
                }
                0x05 => {
                    let f = ctrl.pop().ok_or_else(|| WasmTrap::Malformed("else".into()))?;
                    normalize_results(&mut stack, f.base, f.arity)?;
                    pc = f.end_pc + 1;
                }
                0x0b => match ctrl.pop() {
                    Some(f) => normalize_results(&mut stack, f.base, f.arity)?,
                    None => return Ok(function_result(&stack, n_results)?),
                },
                0x0c => {
                    let mut r = Reader::at(code, pc);
                    let d = r.read_u32()? as usize;
                    match do_branch(&mut ctrl, &mut stack, d, n_results)? {
                        Some(next) => pc = next,
                        None => return Ok(function_result(&stack, n_results)?),
                    }
                }
                0x0d => {
                    let mut r = Reader::at(code, pc);
                    let d = r.read_u32()? as usize;
                    pc = r.pos;
                    let cond = pop(&mut stack)? as i32;
                    if cond != 0 {
                        match do_branch(&mut ctrl, &mut stack, d, n_results)? {
                            Some(next) => pc = next,
                            None => return Ok(function_result(&stack, n_results)?),
                        }
                    }
                }
                0x0e => {
                    let mut r = Reader::at(code, pc);
                    let count = r.read_u32()? as usize;
                    let mut labels: Vec<usize> = Vec::with_capacity(count.min(1024));
                    for _ in 0..count {
                        labels.push(r.read_u32()? as usize);
                    }
                    let default = r.read_u32()? as usize;
                    let index = pop(&mut stack)? as u32 as usize;
                    let d = labels.get(index).copied().unwrap_or(default);
                    match do_branch(&mut ctrl, &mut stack, d, n_results)? {
                        Some(next) => pc = next,
                        None => return Ok(function_result(&stack, n_results)?),
                    }
                }
                0x0f => return Ok(function_result(&stack, n_results)?),
                0x10 => {
                    let mut r = Reader::at(code, pc);
                    let idx = r.read_u32()? as usize;
                    pc = r.pos;
                    let cty = &module.types[module.functions[idx].type_idx];
                    let np = cty.params.len();
                    if stack.len() < np {
                        return Err(WasmTrap::Malformed("stack".into()));
                    }
                    let start = stack.len() - np;
                    let call_args: Vec<u64> = stack.drain(start..).collect();
                    let res = self.call(idx, &call_args, depth + 1)?;
                    if cty.results.len() == 1 {
                        stack.push(res);
                    }
                }
                0x11 => return Err(WasmTrap::InvalidOpcode(op)),
                0x1a => {
                    pop(&mut stack)?;
                }
                0x1b | 0x1c => {
                    if op == 0x1c {
                        let mut r = Reader::at(code, pc);
                        let n = r.read_u32()? as usize;
                        for _ in 0..n {
                            let t = r.read_byte()?;
                            if !is_valtype(t) {
                                return Err(WasmTrap::Malformed("select".into()));
                            }
                        }
                        pc = r.pos;
                    }
                    let c = pop(&mut stack)? as i32;
                    let b = pop(&mut stack)?;
                    let a = pop(&mut stack)?;
                    stack.push(if c != 0 { a } else { b });
                }
                0x20..=0x22 => {
                    let mut r = Reader::at(code, pc);
                    let idx = r.read_u32()? as usize;
                    pc = r.pos;
                    match op {
                        0x20 => stack.push(locals[idx]),
                        0x21 => locals[idx] = pop(&mut stack)?,
                        _ => {
                            let v = match stack.last() {
                                Some(&v) => v,
                                None => return Err(WasmTrap::Malformed("stack".into())),
                            };
                            locals[idx] = v;
                        }
                    }
                }
                0x23 => {
                    let mut r = Reader::at(code, pc);
                    let idx = r.read_u32()? as usize;
                    pc = r.pos;
                    stack.push(self.globals[idx]);
                }
                0x24 => {
                    let mut r = Reader::at(code, pc);
                    let idx = r.read_u32()? as usize;
                    pc = r.pos;
                    if !module.globals[idx].mutable {
                        return Err(WasmTrap::Malformed("gconst".into()));
                    }
                    self.globals[idx] = pop(&mut stack)?;
                }
                0x28..=0x3e => {
                    let mut r = Reader::at(code, pc);
                    let _align = r.read_u32()?;
                    let offset = r.read_u32()?;
                    pc = r.pos;
                    if op <= 0x35 {
                        let ix = (op - 0x28) as usize;
                        let v = load_mem(&mut stack, &self.memory, offset, LOAD_N[ix] as usize)?;
                        let sh = LOAD_SHIFT[ix];
                        if sh == 0 {
                            stack.push(v);
                        } else {
                            stack.push(((v << sh) as i64 >> sh) as u64);
                        }
                    } else {
                        store_mem(&mut stack, &mut self.memory, offset, STORE_N[(op - 0x36) as usize] as usize)?;
                    }
                }
                0x3f | 0x40 => {
                    let mut r = Reader::at(code, pc);
                    let mem = r.read_u32()?;
                    pc = r.pos;
                    if mem != 0 {
                        return Err(WasmTrap::Malformed("mem idx".into()));
                    }
                    if op == 0x3f {
                        push_i32(&mut stack, (self.memory.len() / PAGE_SIZE) as i32);
                    } else {
                        let delta = pop(&mut stack)? as u32 as usize;
                        let current = self.memory.len() / PAGE_SIZE;
                        let new_pages = current.saturating_add(delta);
                        let mut grown = false;
                        if new_pages <= self.max_pages && new_pages <= 65536 {
                            let add = delta.saturating_mul(PAGE_SIZE);
                            if self.memory.try_reserve(add).is_ok() {
                                self.memory.resize(new_pages * PAGE_SIZE, 0);
                                grown = true;
                            }
                        }
                        push_i32(&mut stack, if grown { current as i32 } else { -1 });
                    }
                }
                0x41 => {
                    let mut r = Reader::at(code, pc);
                    let v = r.read_i32()?;
                    pc = r.pos;
                    push_i32(&mut stack, v);
                }
                0x42 => {
                    let mut r = Reader::at(code, pc);
                    let v = r.read_i64()?;
                    pc = r.pos;
                    stack.push(v as u64);
                }
                0x43 => {
                    let mut r = Reader::at(code, pc);
                    let v = r.read_f32()?;
                    pc = r.pos;
                    stack.push(v.to_bits() as u64);
                }
                0x44 => {
                    let mut r = Reader::at(code, pc);
                    let v = r.read_f64()?;
                    pc = r.pos;
                    stack.push(v.to_bits());
                }
                0x45..=0x4f => cmp_i32(op, &mut stack)?,
                0x50..=0x5a => cmp_i64(op, &mut stack)?,
                0x5b..=0x60 => cmp_f32(op, &mut stack)?,
                0x61..=0x66 => cmp_f64(op, &mut stack)?,
                0x67..=0x78 => arith_i32(op, &mut stack)?,
                0x79..=0x8a => arith_i64(op, &mut stack)?,
                0x8b..=0x98 => arith_f32(op, &mut stack)?,
                0x99..=0xa6 => arith_f64(op, &mut stack)?,
                0xa7..=0xc4 => convert(op, &mut stack)?,
                _ => return Err(WasmTrap::InvalidOpcode(op)),
            }
        }
    }
}

impl WasmModule {
    pub fn execute(&self, func_name: &str, args: &[i64], max_fuel: u64, max_memory_mb: usize) -> Result<i64, WasmTrap> {
        Ok(self.execute_value(func_name, args, max_fuel, max_memory_mb)?.as_i64())
    }

    pub fn execute_value(
        &self,
        func_name: &str,
        args: &[i64],
        max_fuel: u64,
        max_memory_mb: usize,
    ) -> Result<WasmValue, WasmTrap> {
        let idx = self
            .exports
            .iter()
            .find(|(n, _)| n == func_name)
            .map(|&(_, i)| i)
            .ok_or_else(|| WasmTrap::FunctionNotFound(func_name.to_string()))?;
        let func = self
            .functions
            .get(idx)
            .ok_or_else(|| WasmTrap::FunctionNotFound(func_name.to_string()))?;
        let ty = self
            .types
            .get(func.type_idx)
            .ok_or_else(|| WasmTrap::Malformed("export type".into()))?;
        if args.len() != ty.params.len() {
            return Err(WasmTrap::Malformed(format!(
                "{} args != {}",
                ty.params.len(),
                args.len()
            )));
        }

        let allowed_pages = max_memory_mb.min(MAX_MEMORY_MB_CAP).saturating_mul(16).min(65536);
        if self.initial_pages > allowed_pages {
            return Err(WasmTrap::Oom(format!("{} pages > {max_memory_mb}", self.initial_pages)));
        }
        let max_pages = self.max_pages.min(allowed_pages).min(65536);
        if self.initial_pages > max_pages {
            return Err(WasmTrap::Oom("mem init max".into()));
        }

        let initial_bytes = self.initial_pages.saturating_mul(PAGE_SIZE);
        let mut memory: Vec<u8> = Vec::new();
        if initial_bytes > 0 {
            if memory.try_reserve_exact(initial_bytes).is_err() {
                return Err(WasmTrap::Oom("alloc".into()));
            }
            memory.resize(initial_bytes, 0);
        }
        for seg in &self.data {
            let end = seg
                .offset
                .checked_add(seg.bytes.len())
                .ok_or(WasmTrap::OutOfBounds(seg.offset, seg.bytes.len()))?;
            match memory.get_mut(seg.offset..end) {
                Some(dst) => dst.copy_from_slice(&seg.bytes),
                None => return Err(WasmTrap::OutOfBounds(seg.offset, seg.bytes.len())),
            }
        }

        let mut vm = Vm {
            module: self,
            fuel: max_fuel,
            memory,
            max_pages,
            globals: self.globals.iter().map(|g| g.init).collect(),
        };
        let words: Vec<u64> = args.iter().map(|&a| a as u64).collect();
        let raw = vm.call(idx, &words, 0)?;
        Ok(match ty.results.first().copied() {
            None => WasmValue::I32(0),
            Some(0x7f) => WasmValue::I32(raw as i32),
            Some(0x7e) => WasmValue::I64(raw as i64),
            Some(0x7d) => WasmValue::F32(f32::from_bits(raw as u32)),
            Some(0x7c) => WasmValue::F64(f64::from_bits(raw)),
            Some(_) => WasmValue::I64(raw as i64),
        })
    }
}


// ── JS Bridge: sofuu.wasm.* ─────────────────────────────────────────────────

unsafe extern "C" fn js_wasm_validate(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::JS_ThrowTypeError(ctx, c"validate: path/Uint8Array".as_ptr());
    }

    let bytes = match extract_wasm_bytes(ctx, *argv) {
        Ok(b) => b,
        Err(e) => return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(),
            std::ffi::CString::new(e).unwrap_or_default().as_ptr()),
    };

    match super::wasm_engine::load(&bytes) {
        Ok(module) => {
            let obj = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(ctx, obj, c"valid".as_ptr(), qjs::sofuu_js_new_bool(ctx, 1));
            let arr = qjs::JS_NewArray(ctx);
            for (i, name) in module.exports().iter().enumerate() {
                let s = std::ffi::CString::new(name.as_str()).unwrap_or_default();
                qjs::JS_SetPropertyUint32(ctx, arr, i as u32, qjs::JS_NewString(ctx, s.as_ptr()));
            }
            qjs::JS_SetPropertyStr(ctx, obj, c"exports".as_ptr(), arr);
            qjs::JS_SetPropertyStr(ctx, obj, c"initialPages".as_ptr(), qjs::sofuu_js_new_int64(ctx, (module.mem_usage() / PAGE_SIZE) as i64));
            obj
        }
        Err(e) => {
            let obj = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(ctx, obj, c"valid".as_ptr(), qjs::sofuu_js_new_bool(ctx, 0));
            let msg = std::ffi::CString::new(e.to_string()).unwrap_or_default();
            qjs::JS_SetPropertyStr(ctx, obj, c"error".as_ptr(), qjs::JS_NewString(ctx, msg.as_ptr()));
            obj
        }
    }
}

unsafe fn js_to_i64_val(ctx: *mut JSContext, val: JSValueConst) -> i64 {
    let mut out: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut out, val);
    out
}

unsafe extern "C" fn js_wasm_run(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 {
        return qjs::JS_ThrowTypeError(ctx, c"wasm.run(bytes, fn, args?, opts?)".as_ptr());
    }

    let bytes = match extract_wasm_bytes(ctx, *argv) {
        Ok(b) => b,
        Err(e) => return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(),
            std::ffi::CString::new(e).unwrap_or_default().as_ptr()),
    };

    let func_name = match qjs_to_string(ctx, *argv.add(1)) {
        Some(s) => s,
        None => return qjs::JS_ThrowTypeError(ctx, c"funcName not string".as_ptr()),
    };

    let module = match super::wasm_engine::load(&bytes) {
        Ok(m) => m,
        Err(e) => {
            let msg = std::ffi::CString::new(e.to_string()).unwrap_or_default();
            return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), msg.as_ptr());
        }
    };

    // Float parameters arrive from JS as ordinary JS numbers; convert those to
    // raw float bit patterns according to the exported signature.
    let param_types = module.param_types(&func_name);
    let mut args = Vec::new();
    if argc >= 3 {
        let args_val = *argv.add(2);
        if qjs::JS_IsArray(ctx, args_val) != 0 {
            let len_val = qjs::JS_GetPropertyStr(ctx, args_val, c"length".as_ptr());
            let len = js_to_i64_val(ctx, len_val).max(0) as usize;
            qjs::sofuu_js_free_value(ctx, len_val);
            if len > super::wasm_engine::MAX_ARGS {
                return qjs::JS_ThrowTypeError(ctx, c"E_INVALID: too many WASM arguments".as_ptr());
            }
            for i in 0..len as u32 {
                let el = qjs::JS_GetPropertyUint32(ctx, args_val, i);
                let v = match param_types.get(i as usize).copied() {
                    Some(0x7d) => {
                        let mut out = 0f64;
                        qjs::JS_ToFloat64(ctx, &mut out, el);
                        (out as f32).to_bits() as u64 as i64
                    }
                    Some(0x7c) => {
                        let mut out = 0f64;
                        qjs::JS_ToFloat64(ctx, &mut out, el);
                        out.to_bits() as i64
                    }
                    _ => js_to_i64_val(ctx, el),
                };
                qjs::sofuu_js_free_value(ctx, el);
                args.push(v);
            }
        }
    }

    let mut max_fuel = 500_000u64;
    let mut max_memory_mb = 32usize;
    if argc >= 4 {
        let opts = *argv.add(3);
        if qjs::is_object(opts) {
            let f = qjs::JS_GetPropertyStr(ctx, opts, c"fuel".as_ptr());
            if !qjs::is_undefined(f) {
                let v = js_to_i64_val(ctx, f);
                if v > 0 {
                    max_fuel = (v as u64).min(super::wasm_engine::MAX_FUEL);
                }
            }
            qjs::sofuu_js_free_value(ctx, f);

            let m = qjs::JS_GetPropertyStr(ctx, opts, c"maxMemoryMb".as_ptr());
            if !qjs::is_undefined(m) {
                let v = js_to_i64_val(ctx, m);
                if v > 0 {
                    max_memory_mb = v as usize;
                }
            }
            qjs::sofuu_js_free_value(ctx, m);
        }
    }

    match module.call_with_fuel(&func_name, &args, max_fuel, max_memory_mb) {
        Ok(WasmValue::I32(v)) => qjs::sofuu_js_new_int32(ctx, v),
        Ok(WasmValue::I64(v)) => qjs::sofuu_js_new_int64(ctx, v),
        Ok(WasmValue::F32(v)) => qjs::sofuu_js_new_float64(ctx, v as f64),
        Ok(WasmValue::F64(v)) => qjs::sofuu_js_new_float64(ctx, v),
        Err(trap) => {
            let msg = std::ffi::CString::new(trap.to_string()).unwrap_or_default();
            qjs::JS_ThrowInternalError(ctx, c"%s".as_ptr(), msg.as_ptr())
        }
    }
}

fn extract_wasm_bytes(ctx: *mut JSContext, val: JSValueConst) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let max = super::wasm_engine::MAX_MODULE_BYTES;
    let oversized = || "E_INVALID: WASM module exceeds 4 MiB".to_string();
    if unsafe { qjs::sofuu_js_is_string(val) } != 0 {
        let path = qjs_to_string(ctx, val).ok_or("E_INVALID: expected a WASM path")?;
        let target = unsafe { super::policy::gate_fs(ctx, super::policy::FsKind::Read, &path) }
            .map_err(|deny| format!("{}: {}", deny.code, deny.message))?;
        let file = std::fs::File::open(target).map_err(|e| format!("E_IO: read {path}: {e}"))?;
        let mut bytes = Vec::new();
        file.take(max as u64 + 1).read_to_end(&mut bytes)
            .map_err(|e| format!("E_IO: read {path}: {e}"))?;
        return if bytes.len() > max { Err(oversized()) } else { Ok(bytes) };
    }
    unsafe {
        let mut size = 0;
        let ptr = qjs::JS_GetArrayBuffer(ctx, &mut size, val);
        if !ptr.is_null() {
            return if size > max { Err(oversized()) } else {
                Ok(std::slice::from_raw_parts(ptr, size).to_vec())
            };
        }
        qjs::sofuu_js_free_value(ctx, qjs::JS_GetException(ctx));
        let mut offset = 0;
        let mut length = 0;
        let mut width = 0;
        let buffer = qjs::JS_GetTypedArrayBuffer(ctx, val, &mut offset, &mut length, &mut width);
        if qjs::is_exception(buffer) {
            qjs::sofuu_js_free_value(ctx, qjs::JS_GetException(ctx));
            return Err("E_INVALID: expected a WASM path, ArrayBuffer or Uint8Array".into());
        }
        let ptr = qjs::JS_GetArrayBuffer(ctx, &mut size, buffer);
        let result = if length > max {
            Err(oversized())
        } else if ptr.is_null() || width != 1 || !offset.checked_add(length).is_some_and(|end| end <= size) {
            Err("E_INVALID: expected an attached byte array".into())
        } else {
            Ok(std::slice::from_raw_parts(ptr.add(offset), length).to_vec())
        };
        qjs::sofuu_js_free_value(ctx, buffer);
        result
    }
}

fn qjs_to_string(ctx: *mut JSContext, val: JSValueConst) -> Option<String> {
    unsafe {
        let ptr = qjs::sofuu_js_to_cstring(ctx, val);
        if ptr.is_null() {
            return None;
        }
        let s = std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, ptr);
        Some(s)
    }
}

pub unsafe fn mod_wasm_register(ctx: *mut JSContext) {
    let global = qjs::sofuu_js_get_global_object(ctx);
    let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());
    if qjs::is_undefined(sofuu_obj) {
        sofuu_obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(
            ctx,
            global,
            c"sofuu".as_ptr(),
            qjs::sofuu_js_dup_value(ctx, sofuu_obj),
        );
    }

    let wasm_obj = qjs::sofuu_js_new_object(ctx);
    let validate_fn = qjs::sofuu_js_new_cfunction(ctx, js_wasm_validate, c"validate".as_ptr(), 1);
    qjs::sofuu_js_set_property_str(ctx, wasm_obj, c"validate".as_ptr(), validate_fn);

    let run_fn = qjs::sofuu_js_new_cfunction(ctx, js_wasm_run, c"run".as_ptr(), 4);
    qjs::sofuu_js_set_property_str(ctx, wasm_obj, c"run".as_ptr(), run_fn);

    qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"wasm".as_ptr(), wasm_obj);

    qjs::sofuu_js_free_value(ctx, sofuu_obj);
    qjs::sofuu_js_free_value(ctx, global);
}


#[cfg(test)]
mod tests {
    use super::*;

    fn uleb(mut v: u32) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
        out
    }

    fn sleb(mut v: i64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            let sign_set = (byte & 0x40) != 0;
            if (v == 0 && !sign_set) || (v == -1 && sign_set) {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
        out
    }

    fn section(id: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![id];
        out.extend(uleb(body.len() as u32));
        out.extend_from_slice(body);
        out
    }

    fn with_header(sections: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        for s in sections {
            out.extend_from_slice(s);
        }
        out
    }

    fn type_sec(types: &[(&[u8], &[u8])]) -> Vec<u8> {
        let mut b = uleb(types.len() as u32);
        for &(params, results) in types {
            b.push(0x60);
            b.extend(uleb(params.len() as u32));
            b.extend_from_slice(params);
            b.extend(uleb(results.len() as u32));
            b.extend_from_slice(results);
        }
        section(1, &b)
    }

    fn func_sec(type_indices: &[u32]) -> Vec<u8> {
        let mut b = uleb(type_indices.len() as u32);
        for &i in type_indices {
            b.extend(uleb(i));
        }
        section(3, &b)
    }

    fn export_sec(exports: &[(&str, u32)]) -> Vec<u8> {
        let mut b = uleb(exports.len() as u32);
        for &(name, idx) in exports {
            b.extend(uleb(name.len() as u32));
            b.extend_from_slice(name.as_bytes());
            b.push(0x00);
            b.extend(uleb(idx));
        }
        section(7, &b)
    }

    fn fn_body(locals: &[(u32, u8)], instructions: &[u8]) -> Vec<u8> {
        let mut out = uleb(locals.len() as u32);
        for &(count, t) in locals {
            out.extend(uleb(count));
            out.push(t);
        }
        out.extend_from_slice(instructions);
        out
    }

    fn code_sec(bodies: &[Vec<u8>]) -> Vec<u8> {
        let mut b = uleb(bodies.len() as u32);
        for body in bodies {
            b.extend(uleb(body.len() as u32));
            b.extend_from_slice(body);
        }
        section(10, &b)
    }

    fn memory_sec(initial: u32, max: Option<u32>) -> Vec<u8> {
        let mut b = uleb(1);
        match max {
            Some(m) => {
                b.push(0x01);
                b.extend(uleb(initial));
                b.extend(uleb(m));
            }
            None => {
                b.push(0x00);
                b.extend(uleb(initial));
            }
        }
        section(5, &b)
    }

    #[test]
    fn test_minimal_wasm_add() {
        // Minimal hand-crafted WASM module exporting add(i32, i32) -> i32
        // (type (func (param i32 i32) (result i32)))
        // (func (export "add") (param i32 i32) (result i32)
        //   local.get 0
        //   local.get 1
        //   i32.add)
        let wasm = [
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // Type section
            0x03, 0x02, 0x01, 0x00, // Function section
            0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00, // Export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // Code
        ];

        let module = WasmModule::parse(&wasm).expect("parses valid wasm");
        assert!(module.exports.iter().any(|(n, _)| n == "add"));
        let res = module.execute("add", &[15, 27], 1000, 16).expect("executes add");
        assert_eq!(res, 42);
        #[cfg(feature = "wasm-wasmtime")]
        super::super::wasm_engine::assert_same_result(&module, &wasm, "add", &[15, 27]);
    }

    #[test]
    fn test_wasm_timeout_trap() {
        // (func (export "loop") (loop $l (br $l)))
        let wasm = [
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // Type
            0x03, 0x02, 0x01, 0x00, // Function
            0x07, 0x08, 0x01, 0x04, 0x6c, 0x6f, 0x6f, 0x70, 0x00, 0x00, // Export "loop"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x03, 0x40, 0x0c, 0x00, 0x0b, 0x0b, // loop; br 0; end; end
        ];
        let module = WasmModule::parse(&wasm).expect("parses");
        let trap = module.execute("loop", &[], 200, 16).unwrap_err();
        assert!(matches!(trap, WasmTrap::Timeout(_)), "got {trap:?}");
        assert!(trap.to_string().contains("E_TIMEOUT"));
    }

    #[test]
    fn test_wasm_nop_fuel_is_per_instruction() {
        // Same shape as the old timeout example: three nops then end. With a
        // fuel budget of 2 the third instruction must hit E_TIMEOUT.
        let wasm = [
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x02, 0x01, 0x00,
            0x07, 0x08, 0x01, 0x04, 0x6c, 0x6f, 0x6f, 0x70, 0x00, 0x00,
            0x0a, 0x07, 0x01, 0x05, 0x00, 0x01, 0x01, 0x01, 0x0b,
        ];
        let module = WasmModule::parse(&wasm).expect("parses nop module");
        let trap = module.execute("loop", &[], 2, 16).unwrap_err();
        assert!(matches!(trap, WasmTrap::Timeout(_)), "got {trap:?}");
        // Four instructions (3 nops + end) fit in a budget of 4.
        assert_eq!(module.execute("loop", &[], 4, 16).unwrap(), 0);
    }

    #[test]
    fn test_wasm_stack_underflow_traps() {
        let m = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("under", 0)]),
            code_sec(&[fn_body(&[], &[0x6a, 0x0b])]),
        ]);
        let module = WasmModule::parse(&m).expect("structurally valid");
        let trap = module.execute("under", &[], 100, 16).unwrap_err();
        assert!(matches!(trap, WasmTrap::Malformed(_)), "got {trap:?}");

        // A function that returns without producing its declared result.
        let m = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("empty", 0)]),
            code_sec(&[fn_body(&[], &[0x0b])]),
        ]);
        let module = WasmModule::parse(&m).expect("empty result body parses");
        let trap = module.execute("empty", &[], 100, 16).unwrap_err();
        assert!(matches!(trap, WasmTrap::Malformed(_)), "got {trap:?}");
    }

    #[test]
    fn test_wasm_malformed_inputs_do_not_panic() {
        // Header + truncated unsigned LEB128 section length.
        let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        m.extend_from_slice(&[0x01, 0x80]);
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));

        // Truncated unsigned LEB128 in a type section.
        let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        m.extend(section(1, &[0x01, 0x60, 0x80]));
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));

        // Section length larger than the module.
        let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        m.extend_from_slice(&[0x01, 0xff, 0xff, 0xff, 0xff, 0x0f]);
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));

        // Section body shorter than its declared entries.
        let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        m.extend(section(1, &[0x05, 0x60]));
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));

        // Extra trailing bytes inside a section.
        let mut m = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        m.extend(section(1, &[0x01, 0x60, 0x00, 0x00, 0xff]));
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));

        // Function body truncated in the middle of an i32.const immediate.
        let m = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("f", 0)]),
            code_sec(&[fn_body(&[], &[0x41, 0x80])]),
        ]);
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));

        // Invalid export function index.
        let m = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("f", 7)]),
            code_sec(&[fn_body(&[], &[0x41, 0x00, 0x0b])]),
        ]);
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));

        // Function-level unknown opcode.
        let m = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("f", 0)]),
            code_sec(&[fn_body(&[], &[0xfe, 0x0b])]),
        ]);
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::InvalidOpcode(0xfe))));

        // Non-empty table section is an explicit unsupported error.
        let m = with_header(&[section(4, &[0x01])]);
        assert!(matches!(WasmModule::parse(&m), Err(WasmTrap::Malformed(_))));
    }

    #[test]
    fn test_wasm_rejects_imports() {
        // Import section with one entry is rejected outright (no host imports).
        let m = with_header(&[section(2, &[0x01])]);
        let err = WasmModule::parse(&m).unwrap_err();
        assert!(matches!(err, WasmTrap::Malformed(_)), "got {err:?}");
        assert!(err.to_string().contains("import"));
        // An empty import section is accepted.
        let m = with_header(&[section(2, &[0x00])]);
        assert!(WasmModule::parse(&m).is_ok());
    }

    #[test]
    fn test_globals_and_data_segments() {
        // (global i32 (mut 5)), (global i32 9), (memory 1)
        // (data (offset 0) "\07\00\00\00")
        let mut globals = uleb(2);
        globals.extend_from_slice(&[0x7f, 0x01, 0x41, 0x05, 0x0b]);
        globals.extend_from_slice(&[0x7f, 0x00, 0x41, 0x09, 0x0b]);
        let mut data = uleb(1);
        data.push(0x00);
        data.extend_from_slice(&[0x41, 0x00, 0x0b]);
        data.extend(uleb(4));
        data.extend_from_slice(&[0x07, 0x00, 0x00, 0x00]);
        let m = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0, 0, 0]),
            memory_sec(1, None),
            section(6, &globals),
            export_sec(&[("init", 0), ("loaded", 1), ("bump", 2)]),
            code_sec(&[
                fn_body(&[], &[0x23, 0x00, 0x0b]),
                fn_body(&[], &[0x41, 0x00, 0x28, 0x02, 0x00, 0x0b]),
                fn_body(&[], &[0x41, 0x0b, 0x24, 0x00, 0x23, 0x00, 0x0b]),
            ]),
            section(11, &data),
        ]);
        let module = WasmModule::parse(&m).expect("parses globals/data module");
        assert_eq!(module.globals.len(), 2);
        assert_eq!(module.data.len(), 1);
        assert_eq!(module.execute("init", &[], 1000, 16).unwrap(), 5);
        assert_eq!(module.execute("loaded", &[], 1000, 16).unwrap(), 7);
        assert_eq!(module.execute("bump", &[], 1000, 16).unwrap(), 11);
    }

    #[test]
    fn test_i32_signed_leb_negative() {
        let m = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("minus1", 0)]),
            code_sec(&[fn_body(&[], &[0x41, 0x7f, 0x0b])]),
        ]);
        assert_eq!(WasmModule::parse(&m).unwrap().execute("minus1", &[], 100, 16).unwrap(), -1);
    }

    #[test]
    fn test_loop_br_if_sum() {
        let code = [
            0x41, 0x00, 0x21, 0x02, // acc = 0
            0x41, 0x01, 0x21, 0x01, // i = 1
            0x02, 0x40, // block
            0x03, 0x40, //   loop
            0x20, 0x01, 0x20, 0x00, 0x4a, 0x0d, 0x01, // i > n ? br_if 1
            0x20, 0x02, 0x20, 0x01, 0x6a, 0x21, 0x02, // acc += i
            0x20, 0x01, 0x41, 0x01, 0x6a, 0x21, 0x01, // i += 1
            0x0c, 0x00, //   br 0
            0x0b, // end loop
            0x0b, // end block
            0x20, 0x02, // local.get acc
            0x0b, // end func
        ];
        let m = with_header(&[
            type_sec(&[(&[0x7f], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("sum", 0)]),
            code_sec(&[fn_body(&[(2, 0x7f)], &code)]),
        ]);
        let module = WasmModule::parse(&m).expect("parses sum loop module");
        assert_eq!(module.execute("sum", &[10], 100_000, 16).unwrap(), 55);
        assert_eq!(module.execute("sum", &[1], 100_000, 16).unwrap(), 1);
        assert_eq!(module.execute("sum", &[0], 100_000, 16).unwrap(), 0);
        let trap = module.execute("sum", &[1000], 50, 16).unwrap_err();
        assert!(matches!(trap, WasmTrap::Timeout(_)), "got {trap:?}");
    }

    #[test]
    fn test_call_recursion_and_depth_limit() {
        let code = [
            0x20, 0x00, 0x45, // local.get 0; i32.eqz
            0x04, 0x7f, // if (result i32)
            0x41, 0x00, // i32.const 0
            0x05, // else
            0x20, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x00, 0x6a, // n + sum(n - 1)
            0x0b, // end if
            0x0b, // end func
        ];
        let m = with_header(&[
            type_sec(&[(&[0x7f], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("sum", 0)]),
            code_sec(&[fn_body(&[], &code)]),
        ]);
        let module = WasmModule::parse(&m).expect("parses recursive module");
        assert_eq!(module.execute("sum", &[5], 100_000, 16).unwrap(), 15);
        assert_eq!(module.execute("sum", &[10], 100_000, 16).unwrap(), 55);
        assert_eq!(module.execute("sum", &[64], 1_000_000, 16).unwrap(), 2080);
        let trap = module.execute("sum", &[65], 1_000_000, 16).unwrap_err();
        assert!(matches!(trap, WasmTrap::Oom(_)), "got {trap:?}");
    }

    #[test]
    fn test_if_else_and_select() {
        let if_code = [
            0x20, 0x00, // local.get 0
            0x04, 0x7f, // if (result i32)
            0x41, 0x0a, // i32.const 10
            0x05, // else
            0x41, 0x14, // i32.const 20
            0x0b, // end if
            0x0b, // end func
        ];
        let sel_code = [0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x1b, 0x0b];
        let m = with_header(&[
            type_sec(&[(&[0x7f], &[0x7f]), (&[0x7f, 0x7f, 0x7f], &[0x7f])]),
            func_sec(&[0, 1]),
            export_sec(&[("choose", 0), ("sel", 1)]),
            code_sec(&[fn_body(&[], &if_code), fn_body(&[], &sel_code)]),
        ]);
        let module = WasmModule::parse(&m).expect("parses if/select module");
        assert_eq!(module.execute("choose", &[1], 1000, 16).unwrap(), 10);
        assert_eq!(module.execute("choose", &[0], 1000, 16).unwrap(), 20);
        assert_eq!(module.execute("sel", &[7, 9, 1], 1000, 16).unwrap(), 7);
        assert_eq!(module.execute("sel", &[7, 9, 0], 1000, 16).unwrap(), 9);
    }

    #[test]
    fn test_br_table_dispatch() {
        let code = [
            0x02, 0x40, // block (outer)
            0x02, 0x40, // block (inner)
            0x20, 0x00, // local.get 0
            0x0e, 0x02, 0x00, 0x01, 0x00, // br_table 0 1 (default 0)
            0x0b, // end inner
            0x41, 0x0a, // i32.const 10
            0x0f, // return
            0x0b, // end outer
            0x41, 0x14, // i32.const 20
            0x0b, // end func
        ];
        let m = with_header(&[
            type_sec(&[(&[0x7f], &[0x7f])]),
            func_sec(&[0]),
            export_sec(&[("dispatch", 0)]),
            code_sec(&[fn_body(&[], &code)]),
        ]);
        let module = WasmModule::parse(&m).expect("parses br_table module");
        assert_eq!(module.execute("dispatch", &[0], 1000, 16).unwrap(), 10);
        assert_eq!(module.execute("dispatch", &[1], 1000, 16).unwrap(), 20);
        assert_eq!(module.execute("dispatch", &[2], 1000, 16).unwrap(), 10);
    }

    #[test]
    fn test_i64_f32_f64_ops() {
        let m = with_header(&[
            type_sec(&[
                (&[0x7e, 0x7e], &[0x7e]),
                (&[0x7c, 0x7c], &[0x7c]),
                (&[0x7d, 0x7d], &[0x7d]),
                (&[0x7f], &[0x7f]),
                (&[0x7c, 0x7c], &[0x7f]),
            ]),
            func_sec(&[0, 1, 2, 3, 4]),
            export_sec(&[("i64add", 0), ("f64mul", 1), ("f32add", 2), ("popcnt", 3), ("flt", 4)]),
            code_sec(&[
                fn_body(&[], &[0x20, 0x00, 0x20, 0x01, 0x7c, 0x0b]),
                fn_body(&[], &[0x20, 0x00, 0x20, 0x01, 0xa2, 0x0b]),
                fn_body(&[], &[0x20, 0x00, 0x20, 0x01, 0x92, 0x0b]),
                fn_body(&[], &[0x20, 0x00, 0x69, 0x0b]),
                fn_body(&[], &[0x20, 0x00, 0x20, 0x01, 0x63, 0x0b]),
            ]),
        ]);
        let module = WasmModule::parse(&m).expect("parses numeric module");
        assert_eq!(
            module.execute_value("i64add", &[5_000_000_000, 7], 1000, 16).unwrap(),
            WasmValue::I64(5_000_000_007)
        );
        let f64_arg = |v: f64| -> i64 { v.to_bits() as i64 };
        assert_eq!(
            module.execute_value("f64mul", &[f64_arg(1.5), f64_arg(2.0)], 1000, 16).unwrap(),
            WasmValue::F64(3.0)
        );
        let f32_arg = |v: f32| -> i64 { v.to_bits() as u64 as i64 };
        assert_eq!(
            module.execute_value("f32add", &[f32_arg(1.25), f32_arg(2.5)], 1000, 16).unwrap(),
            WasmValue::F32(3.75)
        );
        assert_eq!(module.execute_value("popcnt", &[0b101101], 1000, 16).unwrap(), WasmValue::I32(4));
        assert_eq!(
            module.execute_value("flt", &[f64_arg(1.0), f64_arg(2.0)], 1000, 16).unwrap(),
            WasmValue::I32(1)
        );
        assert_eq!(
            module.execute_value("flt", &[f64_arg(2.0), f64_arg(2.0)], 1000, 16).unwrap(),
            WasmValue::I32(0)
        );
    }

    #[test]
    fn test_memory_load_store_grow_and_oob() {
        let mut oob_code = vec![0x41];
        oob_code.extend(sleb(65536));
        oob_code.extend_from_slice(&[0x28, 0x02, 0x00, 0x0b]);
        let m = with_header(&[
            type_sec(&[(&[0x7f], &[0x7f]), (&[], &[0x7f])]),
            func_sec(&[0, 0, 1]),
            memory_sec(1, Some(2)),
            export_sec(&[("grow", 0), ("grow2", 1), ("oob", 2)]),
            code_sec(&[
                fn_body(&[], &[0x20, 0x00, 0x40, 0x00, 0x0b]),
                // grow twice in one execution: first grows 1->2, second must
                // return -1 because it would exceed the declared max of 2.
                fn_body(&[], &[0x20, 0x00, 0x40, 0x00, 0x1a, 0x20, 0x00, 0x40, 0x00, 0x0b]),
                fn_body(&[], &oob_code),
            ]),
        ]);
        let module = WasmModule::parse(&m).expect("parses memory module");
        assert_eq!(module.execute("grow", &[1], 1000, 16).unwrap(), 1);
        assert_eq!(module.execute("grow2", &[1], 1000, 16).unwrap(), -1);
        let trap = module.execute("oob", &[], 1000, 16).unwrap_err();
        assert!(matches!(trap, WasmTrap::OutOfBounds(..)), "got {trap:?}");

        // store + load round trip
        let mut store_code = Vec::new();
        store_code.extend_from_slice(&[0x41, 0x08]); // i32.const 8
        store_code.push(0x41);
        store_code.extend(sleb(12345));
        store_code.extend_from_slice(&[0x36, 0x02, 0x00]); // i32.store align=2 offset=0
        store_code.extend_from_slice(&[0x41, 0x08, 0x28, 0x02, 0x00, 0x0b]); // i32.const 8; i32.load; end
        let m2 = with_header(&[
            type_sec(&[(&[], &[0x7f])]),
            func_sec(&[0]),
            memory_sec(1, None),
            export_sec(&[("roundtrip", 0)]),
            code_sec(&[fn_body(&[], &store_code)]),
        ]);
        let m2 = WasmModule::parse(&m2).expect("parses store/load module");
        assert_eq!(m2.execute("roundtrip", &[], 1000, 16).unwrap(), 12345);
    }
}
