use super::wasm_plugin::{WasmModule, WasmTrap, WasmValue};

pub(super) const MAX_MODULE_BYTES: usize = 4 * 1024 * 1024;
pub(super) const MAX_ARGS: usize = 1024;
pub(super) const MAX_FUEL: u64 = 10_000_000;
const WASM_PAGE: usize = 64 * 1024;

pub(super) trait WasmEngine {
    fn load_verified(bytes: &[u8]) -> Result<Self, WasmTrap>
    where
        Self: Sized;
    fn exports(&self) -> Vec<String>;
    fn param_types(&self, name: &str) -> Vec<u8>;
    fn mem_usage(&self) -> usize;
    fn call_with_fuel(
        &self,
        name: &str,
        args: &[i64],
        fuel: u64,
        memory_mb: usize,
    ) -> Result<WasmValue, WasmTrap>;
}

impl WasmEngine for WasmModule {
    fn load_verified(bytes: &[u8]) -> Result<Self, WasmTrap> {
        Self::parse(bytes)
    }

    fn exports(&self) -> Vec<String> {
        self.export_names().map(str::to_owned).collect()
    }

    fn param_types(&self, name: &str) -> Vec<u8> {
        self.export_param_types(name)
    }

    fn mem_usage(&self) -> usize {
        self.initial_pages.saturating_mul(WASM_PAGE)
    }

    fn call_with_fuel(
        &self,
        name: &str,
        args: &[i64],
        fuel: u64,
        memory_mb: usize,
    ) -> Result<WasmValue, WasmTrap> {
        self.execute_value(name, args, fuel, memory_mb)
    }
}

pub(super) fn active_engine() -> Result<&'static str, WasmTrap> {
    match std::env::var("SOFUU_WASM_ENGINE").as_deref() {
        Ok("builtin-mvp") => Ok("builtin-mvp"),
        Ok("wasmtime") if cfg!(feature = "wasm-wasmtime") => Ok("wasmtime"),
        Err(std::env::VarError::NotPresent) if cfg!(feature = "wasm-wasmtime") => Ok("wasmtime"),
        Err(std::env::VarError::NotPresent) => Ok("builtin-mvp"),
        _ => Err(WasmTrap::Capability(
            "requested WASM engine is unavailable".into(),
        )),
    }
}

pub(super) fn load(bytes: &[u8]) -> Result<Box<dyn WasmEngine>, WasmTrap> {
    if bytes.len() > MAX_MODULE_BYTES {
        return Err(WasmTrap::Malformed("WASM module exceeds 4 MiB".into()));
    }
    match active_engine()? {
        #[cfg(feature = "wasm-wasmtime")]
        "wasmtime" => Ok(Box::new(mature::Module::load_verified(bytes)?)),
        _ => Ok(Box::new(WasmModule::load_verified(bytes)?)),
    }
}

#[cfg(all(test, feature = "wasm-wasmtime"))]
pub(super) fn assert_same_result(builtin: &WasmModule, bytes: &[u8], name: &str, args: &[i64]) {
    let mature = mature::Module::load_verified(bytes).unwrap();
    assert_eq!(builtin.exports(), mature.exports());
    assert_eq!(builtin.param_types(name), mature.param_types(name));
    assert_eq!(builtin.mem_usage(), mature.mem_usage());
    assert_eq!(
        builtin
            .call_with_fuel(name, args, 1000, 16)
            .unwrap()
            .as_i64(),
        mature
            .call_with_fuel(name, args, 1000, 16)
            .unwrap()
            .as_i64()
    );
}

#[cfg(feature = "wasm-wasmtime")]
mod mature {
    use super::{WasmEngine, WasmTrap, WasmValue, WASM_PAGE};
    use std::sync::OnceLock;
    use wasmtime::{Engine, ExternType, Instance, Store, StoreLimitsBuilder, Val, ValType};

    pub(super) struct Module(wasmtime::Module);

    fn engine() -> Result<&'static Engine, WasmTrap> {
        static ENGINE: OnceLock<Result<Engine, String>> = OnceLock::new();
        ENGINE
            .get_or_init(|| {
                let mut config = wasmtime::Config::new();
                config
                    .consume_fuel(true)
                    .max_wasm_stack(512 * 1024)
                    .wasm_bulk_memory(false)
                    .wasm_multi_memory(false)
                    .wasm_memory64(false)
                    .wasm_multi_value(false)
                    .wasm_tail_call(false)
                    .wasm_relaxed_simd(false)
                    .wasm_simd(false)
                    .wasm_extended_const(false);
                Engine::new(&config).map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| WasmTrap::Capability(e.clone()))
    }

    fn tag(ty: ValType) -> u8 {
        match ty {
            ValType::I32 => 0x7f,
            ValType::I64 => 0x7e,
            ValType::F32 => 0x7d,
            ValType::F64 => 0x7c,
            _ => 0,
        }
    }

    impl WasmEngine for Module {
        fn load_verified(bytes: &[u8]) -> Result<Self, WasmTrap> {
            let module = wasmtime::Module::new(engine()?, bytes)
                .map_err(|e| WasmTrap::Malformed(e.to_string()))?;
            let resources = module.resources_required();
            if module.imports().next().is_some() || resources.num_tables != 0 {
                return Err(WasmTrap::Capability(
                    "WASM imports and tables are disabled".into(),
                ));
            }
            Ok(Self(module))
        }

        fn exports(&self) -> Vec<String> {
            self.0
                .exports()
                .filter_map(|export| {
                    matches!(export.ty(), ExternType::Func(_)).then(|| export.name().to_owned())
                })
                .collect()
        }

        fn param_types(&self, name: &str) -> Vec<u8> {
            match self.0.get_export(name) {
                Some(ExternType::Func(ty)) => ty.params().map(tag).collect(),
                _ => Vec::new(),
            }
        }

        fn mem_usage(&self) -> usize {
            let pages = self
                .0
                .resources_required()
                .max_initial_memory_size
                .unwrap_or(0);
            (pages.min(65536) as usize).saturating_mul(WASM_PAGE)
        }

        fn call_with_fuel(
            &self,
            name: &str,
            args: &[i64],
            fuel: u64,
            memory_mb: usize,
        ) -> Result<WasmValue, WasmTrap> {
            let cap = memory_mb.min(1024) * 1024 * 1024;
            if self.mem_usage() > cap {
                return Err(WasmTrap::Oom("initial WASM memory exceeds limit".into()));
            }
            let engine = self.0.engine();
            let limits = StoreLimitsBuilder::new()
                .memory_size(cap)
                .memories(1)
                .tables(0)
                .instances(1)
                .build();
            let mut store = Store::new(engine, limits);
            store.limiter(|limits| limits);
            store
                .set_fuel(fuel)
                .map_err(|e| WasmTrap::Capability(e.to_string()))?;
            let instance = Instance::new(&mut store, &self.0, &[]).map_err(wasm_error)?;
            let function = instance
                .get_func(&mut store, name)
                .ok_or_else(|| WasmTrap::FunctionNotFound(name.to_string()))?;
            let ty = function.ty(&store);
            if ty.params().len() != args.len() {
                return Err(WasmTrap::Malformed("WASM argument count mismatch".into()));
            }
            let inputs = ty
                .params()
                .zip(args)
                .map(|(ty, bits)| match ty {
                    ValType::I32 => Ok(Val::I32(*bits as i32)),
                    ValType::I64 => Ok(Val::I64(*bits)),
                    ValType::F32 => Ok(Val::F32(*bits as u32)),
                    ValType::F64 => Ok(Val::F64(*bits as u64)),
                    _ => Err(WasmTrap::Capability(
                        "unsupported WASM parameter type".into(),
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut outputs = vec![Val::I32(0); ty.results().len()];
            function
                .call(&mut store, &inputs, &mut outputs)
                .map_err(wasm_error)?;
            match outputs.as_slice() {
                [] => Ok(WasmValue::I64(0)),
                [Val::I32(v)] => Ok(WasmValue::I32(*v)),
                [Val::I64(v)] => Ok(WasmValue::I64(*v)),
                [Val::F32(v)] => Ok(WasmValue::F32(f32::from_bits(*v))),
                [Val::F64(v)] => Ok(WasmValue::F64(f64::from_bits(*v))),
                _ => Err(WasmTrap::Capability("unsupported WASM result type".into())),
            }
        }
    }

    fn wasm_error(error: wasmtime::Error) -> WasmTrap {
        match error.downcast_ref::<wasmtime::Trap>() {
            Some(wasmtime::Trap::OutOfFuel) => WasmTrap::Timeout("fuel".into()),
            Some(wasmtime::Trap::IntegerDivisionByZero) => WasmTrap::DivisionByZero,
            Some(wasmtime::Trap::IntegerOverflow) => WasmTrap::Overflow,
            Some(wasmtime::Trap::UnreachableCodeReached) => WasmTrap::Unreachable,
            _ => WasmTrap::Malformed(error.to_string()),
        }
    }
}
