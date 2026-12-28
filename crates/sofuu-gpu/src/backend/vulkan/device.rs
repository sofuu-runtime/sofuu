//! `vulkan` — device layer of the Vulkan 1.1 renderer.
//!
//! Split from `backend/vulkan.rs` with zero behaviour change (GPU-REL-5).

use super::*;

impl VulkanRenderer {
    /// Create the Vulkan instance/device/swapchain for `surface_info`.
    ///
    /// # Safety
    ///
    /// `surface_info` must hold a live native window handle of the matching `SurfaceKind` that
    /// stays valid for the lifetime of the returned renderer.
    pub unsafe fn new(surface_info: NativeSurface, atlas: &GlyphAtlas) -> Result<Self, String> {
        Self::new_internal(Some(surface_info), atlas, None)
    }

    /// Create a surface-free renderer for headless captures (R6).
    ///
    /// Uses the same instance/device, buffers, pipelines and atlas upload as the windowed
    /// backend, but renders into a `TRANSFER_SRC` image and reads it back through a
    /// host-visible buffer. No window, surface, swapchain or WSI extension is created.
    ///
    /// # Safety
    ///
    /// The caller must ensure the Vulkan loader/ICD is present and that no other thread
    /// concurrently creates or destroys a device through the same dispatch table.
    pub unsafe fn new_offscreen(atlas: &GlyphAtlas) -> Result<Self, String> {
        Self::new_internal(None, atlas, Some((1, 1)))
    }

    pub(super) unsafe fn new_internal(
        surface_info: Option<NativeSurface>,
        atlas: &GlyphAtlas,
        offscreen_size: Option<(u32, u32)>,
    ) -> Result<Self, String> {
        let lib = DynLib::open(&[
            "libvulkan.so.1",
            "libvulkan.so",
            "vulkan-1.dll",
            "libvulkan.1.dylib",
            "libvulkan.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
        ])
        .ok_or_else(|| {
            "E_UI_VULKAN: no libvulkan.so.1 / vulkan-1.dll / libvulkan.dylib on this system"
                .to_string()
        })?;
        let get_instance_proc_ptr = lib.sym("vkGetInstanceProcAddr");
        if get_instance_proc_ptr.is_null() {
            return Err("E_UI_VULKAN: vkGetInstanceProcAddr is missing".to_string());
        }
        let get_instance_proc: PFN_vkGetInstanceProcAddr =
            std::mem::transmute(get_instance_proc_ptr);

        let global = VkGlobalFns::load(&|name| get_instance_proc(ptr::null_mut(), name.as_ptr()))?;

        let mut required: Vec<&CStr> = match surface_info.as_ref().map(|s| s.kind) {
            Some(SurfaceKind::Wayland) => vec![
                VK_KHR_SURFACE_EXTENSION_NAME,
                VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME,
            ],
            Some(SurfaceKind::Xlib) => vec![
                VK_KHR_SURFACE_EXTENSION_NAME,
                VK_KHR_XLIB_SURFACE_EXTENSION_NAME,
            ],
            Some(SurfaceKind::Win32) => vec![
                VK_KHR_SURFACE_EXTENSION_NAME,
                VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
            ],
            Some(SurfaceKind::Android) => vec![
                VK_KHR_SURFACE_EXTENSION_NAME,
                VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
            ],
            // `VkInstanceFns` resolves the four surface query entry points at load time.
            // VK_KHR_surface is a loader-wide WSI extension (no window/surface object is
            // created), so enable it for the offscreen path as well.
            None => vec![VK_KHR_SURFACE_EXTENSION_NAME],
        };
        // MoltenVK is a portability implementation; the loader hides it unless the
        // portability-enumeration extension is enabled at instance creation.
        #[cfg(target_os = "macos")]
        required.push(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        Self::verify_instance_extensions(&global, &required)?;

        let app_name = c"Sofuu UI";
        let engine_name = c"sofuu-gpu";
        let app = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: app_name.as_ptr(),
            applicationVersion: 1,
            pEngineName: engine_name.as_ptr(),
            engineVersion: 1,
            apiVersion: 0x0040_1000, // Vulkan 1.1
        };
        let ext_ptrs: Vec<*const c_char> = required.iter().map(|s| s.as_ptr()).collect();
        #[cfg(target_os = "macos")]
        let instance_flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        #[cfg(not(target_os = "macos"))]
        let instance_flags = 0;
        let instance_info = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: instance_flags,
            pApplicationInfo: &app,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: ext_ptrs.len() as u32,
            ppEnabledExtensionNames: ext_ptrs.as_ptr(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        vk_check(
            (global.vkCreateInstance)(&instance_info, ptr::null(), &mut instance),
            "vkCreateInstance",
        )?;

        let instance_fns = VkInstanceFns::load(&|name| get_instance_proc(instance, name.as_ptr()))?;

        // Platform surface creation entry points are only returned by vkGetInstanceProcAddr when
        // that platform's surface extension is enabled; resolve just the one we requested.
        let surface = match surface_info {
            Some(info) => match Self::create_surface(get_instance_proc, instance, info) {
                Ok(s) => s,
                Err(err) => {
                    (instance_fns.vkDestroyInstance)(instance, ptr::null());
                    return Err(err);
                }
            },
            None => VK_NULL_HANDLE,
        };
        let has_surface = surface != VK_NULL_HANDLE;

        let picked = if has_surface {
            Self::pick_physical_device(&instance_fns, instance, surface)
        } else {
            Self::pick_physical_device_offscreen(&instance_fns, instance)
        };
        let (physical, queue_family) = match picked {
            Ok(v) => v,
            Err(err) => {
                if has_surface {
                    (instance_fns.vkDestroySurfaceKHR)(instance, surface, ptr::null());
                }
                (instance_fns.vkDestroyInstance)(instance, ptr::null());
                return Err(err);
            }
        };
        let mut memory_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
        (instance_fns.vkGetPhysicalDeviceMemoryProperties)(physical, &mut memory_props);

        let priority = 1.0f32;
        let queue_info = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: queue_family,
            queueCount: 1,
            pQueuePriorities: &priority,
        };
        let mut device_exts: Vec<*const c_char> = Vec::new();
        if has_surface {
            device_exts.push(VK_KHR_SWAPCHAIN_EXTENSION_NAME.as_ptr());
        }
        // Portability implementations (MoltenVK) require the subset extension to be enabled.
        #[cfg(target_os = "macos")]
        device_exts.push(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME.as_ptr());
        let device_info = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &queue_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: device_exts.len() as u32,
            ppEnabledExtensionNames: device_exts.as_ptr(),
            pEnabledFeatures: ptr::null(),
        };
        let mut device: VkDevice = ptr::null_mut();
        if let Err(err) = vk_check(
            (instance_fns.vkCreateDevice)(physical, &device_info, ptr::null(), &mut device),
            "vkCreateDevice",
        ) {
            if has_surface {
                (instance_fns.vkDestroySurfaceKHR)(instance, surface, ptr::null());
            }
            (instance_fns.vkDestroyInstance)(instance, ptr::null());
            return Err(err);
        }
        let mut queue: VkQueue = ptr::null_mut();
        let get_device_proc_ptr =
            (instance_fns.vkGetDeviceProcAddr)(device, c"vkGetDeviceProcAddr".as_ptr());
        let get_device_proc: PFN_vkGetDeviceProcAddr = if get_device_proc_ptr.is_null() {
            let p = get_instance_proc(instance, c"vkGetDeviceProcAddr".as_ptr());
            if p.is_null() {
                if has_surface {
                    (instance_fns.vkDestroySurfaceKHR)(instance, surface, ptr::null());
                }
                (instance_fns.vkDestroyInstance)(instance, ptr::null());
                return Err("E_UI_VULKAN: vkGetDeviceProcAddr is unavailable".to_string());
            }
            std::mem::transmute::<
                *const libc::c_void,
                unsafe extern "system" fn(
                    *mut libc::c_void,
                    *const libc::c_char,
                ) -> *const libc::c_void,
            >(p)
        } else {
            std::mem::transmute::<
                *const libc::c_void,
                unsafe extern "system" fn(
                    *mut libc::c_void,
                    *const libc::c_char,
                ) -> *const libc::c_void,
            >(get_device_proc_ptr)
        };
        let device_fns = match VkDeviceFns::load(&|name| {
            let p = get_device_proc(device, name.as_ptr());
            if p.is_null() {
                get_instance_proc(instance, name.as_ptr())
            } else {
                p
            }
        }) {
            Ok(f) => f,
            Err(err) => {
                if has_surface {
                    (instance_fns.vkDestroySurfaceKHR)(instance, surface, ptr::null());
                }
                (instance_fns.vkDestroyInstance)(instance, ptr::null());
                return Err(err);
            }
        };
        (device_fns.vkGetDeviceQueue)(device, queue_family, 0, &mut queue);

        let mut renderer = Self {
            _lib: lib,
            _get_instance_proc: get_instance_proc,
            _global: global,
            instance_fns,
            instance,
            surface,
            physical,
            memory_props,
            device_fns,
            device,
            queue,
            queue_family,
            swapchain: None,
            offscreen: None,
            render_pass: VK_NULL_HANDLE,
            descriptor_layout: VK_NULL_HANDLE,
            descriptor_pool: VK_NULL_HANDLE,
            pipeline_layout: VK_NULL_HANDLE,
            pipelines: [VK_NULL_HANDLE; 7],
            descriptor_sets: [[VK_NULL_HANDLE; 7]; FRAMES_IN_FLIGHT],
            strip_descriptor_sets: [[VK_NULL_HANDLE; 7]; FRAMES_IN_FLIGHT],
            command_pool: VK_NULL_HANDLE,
            command_buffers: [ptr::null_mut(); FRAMES_IN_FLIGHT],
            fences: [VK_NULL_HANDLE; FRAMES_IN_FLIGHT],
            image_available: [VK_NULL_HANDLE; FRAMES_IN_FLIGHT],
            present_semaphores: Vec::new(),
            frames: std::array::from_fn(|_| FrameResources::empty()),
            strip_frames: std::array::from_fn(|_| FrameResources::empty()),
            atlas: None,
            icon_atlas: None,
            emoji_atlas: None,
            image_atlas: None,
            image_page_count: 0,
            frame: 0,
            extent: VkExtent2D {
                width: 1,
                height: 1,
            },
            context_lost: false,
            initialized: false,
            backdrop: None,
            blur_stats: BlurCacheStats::default(),
            atlas_revision: 0,
        };

        renderer.initialize_objects(atlas, offscreen_size)?;
        renderer.initialized = true;
        Ok(renderer)
    }

    pub(super) unsafe fn verify_instance_extensions(
        global: &VkGlobalFns,
        required: &[&CStr],
    ) -> Result<(), String> {
        let mut count = 0u32;
        (global.vkEnumerateInstanceExtensionProperties)(ptr::null(), &mut count, ptr::null_mut());
        let mut props = vec![std::mem::zeroed::<VkExtensionProperties>(); count as usize];
        if count > 0 {
            (global.vkEnumerateInstanceExtensionProperties)(
                ptr::null(),
                &mut count,
                props.as_mut_ptr(),
            );
        }
        for want in required {
            let found = props.iter().take(count as usize).any(|p| {
                let name = unsafe { CStr::from_ptr(p.extensionName.as_ptr()) };
                name == *want
            });
            if !found {
                return Err(format!(
                    "E_UI_VULKAN: required instance extension {} is unavailable",
                    want.to_string_lossy()
                ));
            }
        }
        Ok(())
    }

    pub(super) unsafe fn pick_physical_device(
        f: &VkInstanceFns,
        instance: VkInstance,
        surface: VkSurfaceKHR,
    ) -> Result<(VkPhysicalDevice, u32), String> {
        let mut count = 0u32;
        vk_check(
            (f.vkEnumeratePhysicalDevices)(instance, &mut count, ptr::null_mut()),
            "vkEnumeratePhysicalDevices",
        )?;
        if count == 0 {
            return Err("E_UI_VULKAN: no Vulkan physical devices".to_string());
        }
        let mut devices = vec![ptr::null_mut(); count as usize];
        vk_check(
            (f.vkEnumeratePhysicalDevices)(instance, &mut count, devices.as_mut_ptr()),
            "vkEnumeratePhysicalDevices",
        )?;
        for device in devices.into_iter().take(count as usize) {
            let mut families = 0u32;
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(device, &mut families, ptr::null_mut());
            if families == 0 {
                continue;
            }
            let mut props = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); families as usize];
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(device, &mut families, props.as_mut_ptr());
            for (idx, p) in props.iter().take(families as usize).enumerate() {
                if p.queueFlags & VK_QUEUE_GRAPHICS_BIT == 0 || p.queueCount == 0 {
                    continue;
                }
                let mut supported = 0u32;
                let r = (f.vkGetPhysicalDeviceSurfaceSupportKHR)(
                    device,
                    idx as u32,
                    surface,
                    &mut supported,
                );
                if r == VK_SUCCESS && supported != 0 {
                    return Ok((device, idx as u32));
                }
            }
        }
        Err("E_UI_VULKAN: no graphics queue family supports this surface".to_string())
    }

    /// Pick the first device with a graphics queue. Surface-free variant used by R6.
    pub(super) unsafe fn pick_physical_device_offscreen(
        f: &VkInstanceFns,
        instance: VkInstance,
    ) -> Result<(VkPhysicalDevice, u32), String> {
        let mut count = 0u32;
        vk_check(
            (f.vkEnumeratePhysicalDevices)(instance, &mut count, ptr::null_mut()),
            "vkEnumeratePhysicalDevices",
        )?;
        if count == 0 {
            return Err("E_UI_VULKAN: no Vulkan physical devices".to_string());
        }
        let mut devices = vec![ptr::null_mut(); count as usize];
        vk_check(
            (f.vkEnumeratePhysicalDevices)(instance, &mut count, devices.as_mut_ptr()),
            "vkEnumeratePhysicalDevices",
        )?;
        for device in devices.into_iter().take(count as usize) {
            let mut families = 0u32;
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(device, &mut families, ptr::null_mut());
            if families == 0 {
                continue;
            }
            let mut props = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); families as usize];
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(device, &mut families, props.as_mut_ptr());
            for (idx, p) in props.iter().take(families as usize).enumerate() {
                if p.queueFlags & VK_QUEUE_GRAPHICS_BIT != 0 && p.queueCount != 0 {
                    return Ok((device, idx as u32));
                }
            }
        }
        Err("E_UI_VULKAN: no graphics queue family for offscreen rendering".to_string())
    }

    pub(super) unsafe fn create_surface(
        get_instance_proc: PFN_vkGetInstanceProcAddr,
        instance: VkInstance,
        surface_info: NativeSurface,
    ) -> Result<VkSurfaceKHR, String> {
        unsafe fn proc<T>(
            get: PFN_vkGetInstanceProcAddr,
            instance: VkInstance,
            name: &[u8],
        ) -> Result<T, String> {
            let p = get(instance, name.as_ptr().cast());
            if p.is_null() {
                let label =
                    std::str::from_utf8(&name[..name.len().saturating_sub(1)]).unwrap_or("unknown");
                return Err(format!(
                    "E_UI_VULKAN_MISSING: required entry point `{label}` is unavailable"
                ));
            }
            Ok(std::mem::transmute_copy(&p))
        }

        let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
        let result = match surface_info.kind {
            SurfaceKind::Wayland => {
                let create: PFN_vkCreateWaylandSurfaceKHR =
                    proc(get_instance_proc, instance, b"vkCreateWaylandSurfaceKHR\0")?;
                let info = VkWaylandSurfaceCreateInfoKHR {
                    sType: VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                    pNext: ptr::null(),
                    flags: 0,
                    display: surface_info.display,
                    surface: surface_info.window,
                };
                create(instance, &info, ptr::null(), &mut surface)
            }
            SurfaceKind::Xlib => {
                let create: PFN_vkCreateXlibSurfaceKHR =
                    proc(get_instance_proc, instance, b"vkCreateXlibSurfaceKHR\0")?;
                let info = VkXlibSurfaceCreateInfoKHR {
                    sType: VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR,
                    pNext: ptr::null(),
                    flags: 0,
                    dpy: surface_info.display,
                    window: surface_info.window as usize,
                };
                create(instance, &info, ptr::null(), &mut surface)
            }
            SurfaceKind::Win32 => {
                let create: PFN_vkCreateWin32SurfaceKHR =
                    proc(get_instance_proc, instance, b"vkCreateWin32SurfaceKHR\0")?;
                let info = VkWin32SurfaceCreateInfoKHR {
                    sType: VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                    pNext: ptr::null(),
                    flags: 0,
                    hinstance: surface_info.display,
                    hwnd: surface_info.window,
                };
                create(instance, &info, ptr::null(), &mut surface)
            }
            SurfaceKind::Android => {
                let create: PFN_vkCreateAndroidSurfaceKHR =
                    proc(get_instance_proc, instance, b"vkCreateAndroidSurfaceKHR\0")?;
                let info = VkAndroidSurfaceCreateInfoKHR {
                    sType: VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR,
                    pNext: ptr::null(),
                    flags: 0,
                    window: surface_info.window,
                };
                create(instance, &info, ptr::null(), &mut surface)
            }
        };
        vk_check(result, "vkCreate*SurfaceKHR")?;
        if surface == VK_NULL_HANDLE {
            return Err("E_UI_VULKAN: vkCreate*SurfaceKHR returned VK_NULL_HANDLE".to_string());
        }
        Ok(surface)
    }

    pub fn context_lost(&self) -> bool {
        self.context_lost
    }

    pub fn recover_context(&mut self) {
        let width = self.extent.width.max(1);
        let height = self.extent.height.max(1);
        // Keep `context_lost` set on failure: the next frame retries instead of rendering into
        // a destroyed swapchain.
        self.context_lost = unsafe { self.rebuild_swapchain(width, height) }.is_err();
    }

    /// Replace the platform surface (Android `ANativeWindow` rotation / surface recreation)
    /// while preserving device, buffers, atlas and descriptor sets.
    ///
    /// # Safety
    ///
    /// `surface_info` must hold a live native window handle of the matching `SurfaceKind`.
    pub unsafe fn recreate_surface(&mut self, surface_info: NativeSurface) -> Result<(), String> {
        if surface_info.window.is_null() {
            // Android backgrounded: keep the old objects until a real window returns instead of
            // destroying the swapchain for a NULL ANativeWindow.
            return Err("E_UI_VULKAN: recreate_surface called without a native window".to_string());
        }
        vk_check(
            (self.device_fns.vkDeviceWaitIdle)(self.device),
            "vkDeviceWaitIdle(recreate surface)",
        )?;
        self.destroy_swapchain();
        self.reset_frame_sync()?;
        if self.render_pass != VK_NULL_HANDLE {
            (self.device_fns.vkDestroyRenderPass)(self.device, self.render_pass, ptr::null());
            self.render_pass = VK_NULL_HANDLE;
        }
        for p in &mut self.pipelines {
            if *p != VK_NULL_HANDLE {
                (self.device_fns.vkDestroyPipeline)(self.device, *p, ptr::null());
                *p = VK_NULL_HANDLE;
            }
        }
        if self.surface != VK_NULL_HANDLE {
            (self.instance_fns.vkDestroySurfaceKHR)(self.instance, self.surface, ptr::null());
            self.surface = VK_NULL_HANDLE;
        }
        self.context_lost = true;
        self.surface = Self::create_surface(self._get_instance_proc, self.instance, surface_info)?;
        let mut supported = 0u32;
        vk_check(
            (self.instance_fns.vkGetPhysicalDeviceSurfaceSupportKHR)(
                self.physical,
                self.queue_family,
                self.surface,
                &mut supported,
            ),
            "vkGetPhysicalDeviceSurfaceSupportKHR(recreated)",
        )?;
        if supported == 0 {
            return Err("E_UI_VULKAN: recreated surface has no present support".to_string());
        }
        let width = self.extent.width.max(1);
        let height = self.extent.height.max(1);
        self.create_swapchain(width, height)?;
        self.create_render_pass()?;
        self.create_framebuffers()?;
        self.create_pipelines()?;
        self.context_lost = false;
        Ok(())
    }
}
