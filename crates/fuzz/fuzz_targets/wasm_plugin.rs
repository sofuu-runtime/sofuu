#![no_main]

use libfuzzer_sys::fuzz_target;
use sofuu_core::rt::wasm_plugin::WasmModule;

fuzz_target!(|input: &[u8]| {
    if input.len() > 64 * 1024 {
        return;
    }
    // Exercise both complete modules and sections whose magic survives mutation.
    let mut prefixed = b"\0asm\x01\0\0\0".to_vec();
    prefixed.extend_from_slice(input);
    for bytes in [input, prefixed.as_slice()] {
        if let Ok(module) = WasmModule::parse(bytes) {
            for name in module.export_names().take(4) {
                let args = vec![0; module.export_param_types(name).len().min(64)];
                let _ = module.execute_value(name, &args, 4096, 1);
            }
        }
    }
});
