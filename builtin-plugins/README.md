# builtin-plugins

First-party plugins kept as on-disk source. They are **not embedded** in the binary:
`sofuu plugin list` advertises `@builtin/collab` when its file is reachable, and
`sofuu plugin add @builtin/collab` (optionally `--force`) copies the source into
`./plugins/collab.ts`, where normal discovery finds it. Nothing is auto-loaded and
no repository manifest enables it by default, so an unused plugin costs no boot time
and no binary budget.

## Layout

```
builtin-plugins/
  collab/
    collab.ts          single-file plugin (tools + service)
    README.md          contract, configuration, guarantees and limits
    test/
      collab_test.js   contract suite (drives the real hooks)
      collab_race_worker.js  one process in the cross-process race
      run.sh           sets up a throwaway workspace and runs both suites
```

A built-in plugin is a normal plugin. It does not get a private API, a private
storage format, or a bypass of the 5 shields. The only difference is where the
source comes from at boot.

## Path resolution (checkout and installed binaries)

`src/js/plugins.js` resolves the source lazily as
`builtin-plugins/<name>/<name>.ts` from, in order:

1. `$SOFUU_ROOT` (that one directory, no upward walk);
2. the current working directory and up to 8 of its ancestors;
3. the directory of `process.argv[0]` (the executable) and up to 5 of its ancestors.

Rule 3 is what makes a non-checkout install work without an environment variable:
an archive or npm package carries `builtin-plugins/collab/collab.ts` beside the
executable (or an ancestor within five levels). A checkout needs no setup at all —
the file is already beside the workspace root. With no reachable file, `plugin
list` simply does not advertise the builtin; there is no embedded fallback.

Release packaging keeps that payload in lockstep with the source:

- `scripts/pack/stage_builtin_plugins.sh <dest> [repo-root]` stages
  `builtin-plugins/README.md`, `collab/collab.ts` and `collab/README.md` without
  the tests. `make dist` (macOS), `scripts/cross/cross_compile.sh` (Linux), the
  CUDA CLI kit and the release workflow call it before creating their tarballs.
- `npm/prepack.js` copies the same three files into the npm package, whose root
  is three ancestors above `bin/runtime/sofuu`.
- `scripts/verify-dist.sh` checks platform archives contain
  `builtin-plugins/collab/collab.ts` in addition to LICENSE/NOTICE.

## Running from a checkout without `plugin add`

Point the project manifest at the folder (discovery loads top-level `.js`,
`.ts` and `.wasm` entries and ignores everything else):

```json
{
  "plugins": [{ "source": "./builtin-plugins/collab" }]
}
```

or copy the entry file to `./plugins/` for a local experiment:

```sh
sofuu plugin add @builtin/collab
```

## Bundling a plugin later

When a plugin is approved for a binary profile, the embedding step is:

1. Add `pub const <NAME>_JS: &str = include_str!("../../../builtin-plugins/<name>/<entry>.ts");`
   to `crates/sofuu-core/src/shipped.rs` (release builds additionally need a
   `.bc.gz` snapshot, exactly like the existing drivers).
2. Evaluate it through the existing `eval_shipped_with_bytecode` seam at boot,
   behind the profile gate that selects which built-ins ship.
3. Add the plugin name to that profile's manifest.

No plugin does step 1-3 today. In particular, `collab` is not embedded, not in a
profile list, and not auto-loaded.

## Acceptance

```sh
builtin-plugins/collab/test/run.sh
```

The suite runs in a temp workspace, uses the real `sofuu.fs`, `sofuu.policy`
and service dispatcher, and never touches a model or the network.
