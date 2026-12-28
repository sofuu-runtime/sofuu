//! `vulkan` — swapchain layer of the Vulkan 1.1 renderer.
//!
//! Split from `backend/vulkan.rs` with zero behaviour change (GPU-REL-5).

use super::*;

impl VulkanRenderer {
    pub(super) unsafe fn initialize_objects(
        &mut self,
        atlas: &GlyphAtlas,
        offscreen_size: Option<(u32, u32)>,
    ) -> Result<(), String> {
        let f = self.device_fns;
        let dev = self.device;
        let pool_info = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: self.queue_family,
        };
        vk_check(
            (f.vkCreateCommandPool)(dev, &pool_info, ptr::null(), &mut self.command_pool),
            "vkCreateCommandPool",
        )?;
        let alloc_info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: self.command_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: FRAMES_IN_FLIGHT as u32,
        };
        let mut cbs = [ptr::null_mut(); FRAMES_IN_FLIGHT];
        vk_check(
            (f.vkAllocateCommandBuffers)(dev, &alloc_info, cbs.as_mut_ptr()),
            "vkAllocateCommandBuffers",
        )?;
        self.command_buffers = cbs;

        self.reset_frame_sync()?;

        let mut frames: [FrameResources; FRAMES_IN_FLIGHT] =
            std::array::from_fn(|_| FrameResources::empty());
        for frame in &mut frames {
            let storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            frame.quads = create_host_buffer(&f, dev, &self.memory_props, storage, 256 * 1024)?;
            frame.ribbons = create_host_buffer(&f, dev, &self.memory_props, storage, 128 * 1024)?;
            frame.strokes = create_host_buffer(&f, dev, &self.memory_props, storage, 128 * 1024)?;
            frame.glyphs = create_host_buffer(&f, dev, &self.memory_props, storage, 256 * 1024)?;
            frame.icons = create_host_buffer(&f, dev, &self.memory_props, storage, 64 * 1024)?;
            frame.effects = create_host_buffer(&f, dev, &self.memory_props, storage, 128 * 1024)?;
            frame.particles = create_host_buffer(&f, dev, &self.memory_props, storage, 64 * 1024)?;
            frame.clips = create_host_buffer(&f, dev, &self.memory_props, storage, 64 * 1024)?;
        }
        self.frames = frames;

        // E6 strip layer: a second identical buffer set so one submission can
        // carry app + strip draws without overwriting mapped memory.
        let mut strip_frames: [FrameResources; FRAMES_IN_FLIGHT] =
            std::array::from_fn(|_| FrameResources::empty());
        for frame in &mut strip_frames {
            let storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            frame.quads = create_host_buffer(&f, dev, &self.memory_props, storage, 64 * 1024)?;
            frame.ribbons = create_host_buffer(&f, dev, &self.memory_props, storage, 32 * 1024)?;
            frame.strokes = create_host_buffer(&f, dev, &self.memory_props, storage, 32 * 1024)?;
            frame.glyphs = create_host_buffer(&f, dev, &self.memory_props, storage, 128 * 1024)?;
            frame.icons = create_host_buffer(&f, dev, &self.memory_props, storage, 16 * 1024)?;
            frame.effects = create_host_buffer(&f, dev, &self.memory_props, storage, 32 * 1024)?;
            frame.particles = create_host_buffer(&f, dev, &self.memory_props, storage, 16 * 1024)?;
            frame.clips = create_host_buffer(&f, dev, &self.memory_props, storage, 16 * 1024)?;
        }
        self.strip_frames = strip_frames;

        self.create_descriptor_layout()?;
        if let Some((width, height)) = offscreen_size {
            self.create_offscreen_target(width, height)?;
        } else {
            self.create_swapchain(1024, 680)?;
        }
        self.create_render_pass()?;
        self.create_framebuffers()?;
        self.create_pipelines()?;
        self.atlas = Some(self.create_atlas(atlas.width, atlas.height, &atlas.pixels)?);
        let blank = [0u8; 4];
        let emoji_layers = atlas.emoji_page_count();
        let (emoji_size, emoji_pixels) = if emoji_layers > 0 {
            (sofuu_ui::text::EMOJI_PAGE_SIZE, atlas.emoji_pixels())
        } else {
            (1u32, blank.as_slice())
        };
        self.emoji_atlas = Some(self.create_atlas_ex(
            emoji_size,
            emoji_size,
            emoji_layers.max(1),
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            emoji_pixels,
        )?);
        self.image_atlas = Some(self.create_atlas_ex(
            1,
            1,
            1,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            &[0, 0, 0, 0],
        )?);
        self.image_page_count = 0;
        let icons = sofuu_ui::icons::IconAtlas::builtin();
        self.icon_atlas = Some(self.create_atlas(icons.width, icons.height, &icons.pixels)?);
        self.allocate_descriptor_sets()?;
        self.write_descriptors();
        Ok(())
    }

    /// Create the `TRANSFER_SRC` color image and its readback buffer. The framebuffer is
    /// created later by [`Self::create_framebuffers`] once the render pass exists.
    pub(super) unsafe fn create_offscreen_target(&mut self, width: u32, height: u32) -> Result<(), String> {
        let f = self.device_fns;
        let dev = self.device;
        let width = width.max(1);
        let height = height.max(1);
        let format = VK_FORMAT_R8G8B8A8_UNORM;
        let image_info = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            imageType: VK_IMAGE_TYPE_2D,
            format,
            extent: VkExtent3D {
                width,
                height,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: VkImage = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateImage)(dev, &image_info, ptr::null(), &mut image),
            "vkCreateImage(offscreen)",
        )?;
        let mut req: VkMemoryRequirements = std::mem::zeroed();
        (f.vkGetImageMemoryRequirements)(dev, image, &mut req);
        let ty = find_memory_type(
            &self.memory_props,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )
        .ok_or_else(|| {
            "E_UI_VULKAN: no device-local memory type for the offscreen target".to_string()
        })?;
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: ty,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        if let Err(err) = vk_check(
            (f.vkAllocateMemory)(dev, &alloc, ptr::null(), &mut memory),
            "vkAllocateMemory(offscreen)",
        ) {
            (f.vkDestroyImage)(dev, image, ptr::null());
            return Err(err);
        }
        if let Err(err) = vk_check(
            (f.vkBindImageMemory)(dev, image, memory, 0),
            "vkBindImageMemory(offscreen)",
        ) {
            (f.vkFreeMemory)(dev, memory, ptr::null());
            (f.vkDestroyImage)(dev, image, ptr::null());
            return Err(err);
        }
        let view_info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            image,
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format,
            components: [0, 0, 0, 0],
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
        };
        let mut view: VkImageView = VK_NULL_HANDLE;
        if let Err(err) = vk_check(
            (f.vkCreateImageView)(dev, &view_info, ptr::null(), &mut view),
            "vkCreateImageView(offscreen)",
        ) {
            (f.vkFreeMemory)(dev, memory, ptr::null());
            (f.vkDestroyImage)(dev, image, ptr::null());
            return Err(err);
        }
        let bytes = width as usize * height as usize * 4;
        let readback = match create_host_buffer(
            &f,
            dev,
            &self.memory_props,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            bytes.max(16),
        ) {
            Ok(b) => b,
            Err(err) => {
                (f.vkDestroyImageView)(dev, view, ptr::null());
                (f.vkFreeMemory)(dev, memory, ptr::null());
                (f.vkDestroyImage)(dev, image, ptr::null());
                return Err(err);
            }
        };
        self.offscreen = Some(OffscreenTarget {
            image,
            memory,
            view,
            framebuffer: VK_NULL_HANDLE,
            extent: VkExtent2D { width, height },
            format,
            readback,
        });
        self.extent = VkExtent2D { width, height };
        Ok(())
    }

    pub(super) unsafe fn destroy_offscreen_target(&mut self) {
        let Some(mut target) = self.offscreen.take() else {
            return;
        };
        let f = self.device_fns;
        let dev = self.device;
        if target.framebuffer != VK_NULL_HANDLE {
            (f.vkDestroyFramebuffer)(dev, target.framebuffer, ptr::null());
            target.framebuffer = VK_NULL_HANDLE;
        }
        destroy_host_buffer(&f, dev, &mut target.readback);
        (f.vkDestroyImageView)(dev, target.view, ptr::null());
        (f.vkDestroyImage)(dev, target.image, ptr::null());
        (f.vkFreeMemory)(dev, target.memory, ptr::null());
    }

    pub(super) unsafe fn create_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        let f = self.device_fns;
        let dev = self.device;
        let mut caps: VkSurfaceCapabilitiesKHR = std::mem::zeroed();
        vk_check(
            (self.instance_fns.vkGetPhysicalDeviceSurfaceCapabilitiesKHR)(
                self.physical,
                self.surface,
                &mut caps,
            ),
            "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
        )?;
        let mut format_count = 0u32;
        (self.instance_fns.vkGetPhysicalDeviceSurfaceFormatsKHR)(
            self.physical,
            self.surface,
            &mut format_count,
            ptr::null_mut(),
        );
        let mut formats = vec![std::mem::zeroed::<VkSurfaceFormatKHR>(); format_count as usize];
        if format_count > 0 {
            (self.instance_fns.vkGetPhysicalDeviceSurfaceFormatsKHR)(
                self.physical,
                self.surface,
                &mut format_count,
                formats.as_mut_ptr(),
            );
        }
        let format = formats
            .iter()
            .take(format_count as usize)
            .find(|f| {
                f.format == VK_FORMAT_B8G8R8A8_UNORM
                    && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
            })
            .or_else(|| {
                formats
                    .iter()
                    .take(format_count as usize)
                    .find(|f| f.format == VK_FORMAT_R8G8B8A8_UNORM)
            })
            .or_else(|| formats.iter().take(format_count as usize).next())
            .copied()
            .ok_or_else(|| "E_UI_VULKAN: the surface reports no formats".to_string())?;
        let mut present_mode_count = 0u32;
        let present_query = (self.instance_fns.vkGetPhysicalDeviceSurfacePresentModesKHR)(
            self.physical,
            self.surface,
            &mut present_mode_count,
            ptr::null_mut(),
        );
        let mut present_modes = vec![0u32; present_mode_count as usize];
        if present_query == VK_SUCCESS && present_mode_count > 0 {
            (self.instance_fns.vkGetPhysicalDeviceSurfacePresentModesKHR)(
                self.physical,
                self.surface,
                &mut present_mode_count,
                present_modes.as_mut_ptr(),
            );
        }
        let present_mode = choose_present_mode(&present_modes);
        let mut extent = if caps.currentExtent.width != u32::MAX {
            caps.currentExtent
        } else {
            VkExtent2D {
                width: width.clamp(caps.minImageExtent.width, caps.maxImageExtent.width),
                height: height.clamp(caps.minImageExtent.height, caps.maxImageExtent.height),
            }
        };
        // A minimized window reports a 0×0 current extent. Keep a 1×1 swapchain instead of a
        // zero-area one; `render` skips presentation until the compositor reports a real size.
        extent.width = extent.width.max(1);
        extent.height = extent.height.max(1);
        // Backdrops copy the drawable into a snapshot before blurring it. Only
        // request TRANSFER_SRC when the surface advertises it; otherwise the
        // backend ignores kind-7 markers instead of failing swapchain creation.
        let backdrop_capable = caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT != 0;
        let image_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | if backdrop_capable {
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            } else {
                0
            };
        let mut image_count = caps.minImageCount + 1;
        if caps.maxImageCount > 0 && image_count > caps.maxImageCount {
            image_count = caps.maxImageCount;
        }
        // Sofuu renders a transparent, premultiplied-alpha surface; asking for OPAQUE would
        // discard the alpha channel and turn the window into a black rectangle on compositors.
        let composite =
            if caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR != 0 {
                VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR
            } else if caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR != 0 {
                VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
            } else {
                VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
            };
        let mut info = VkSwapchainCreateInfoKHR {
            sType: VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            pNext: ptr::null(),
            flags: 0,
            surface: self.surface,
            minImageCount: image_count,
            imageFormat: format.format,
            imageColorSpace: format.colorSpace,
            imageExtent: extent,
            imageArrayLayers: 1,
            imageUsage: image_usage,
            imageSharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            preTransform: caps.currentTransform,
            compositeAlpha: composite,
            presentMode: present_mode,
            clipped: 1,
            oldSwapchain: VK_NULL_HANDLE,
        };
        let mut handle: VkSwapchainKHR = VK_NULL_HANDLE;
        let mut created = (f.vkCreateSwapchainKHR)(dev, &info, ptr::null(), &mut handle);
        if created != VK_SUCCESS && present_mode != VK_PRESENT_MODE_FIFO_KHR {
            // MAILBOX is advertised by the surface but not always accepted by the WSI
            // implementation; FIFO is mandatory, so retry before giving up on Vulkan.
            info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
            created = (f.vkCreateSwapchainKHR)(dev, &info, ptr::null(), &mut handle);
        }
        vk_check(created, "vkCreateSwapchainKHR")?;
        let mut count = 0u32;
        (f.vkGetSwapchainImagesKHR)(dev, handle, &mut count, ptr::null_mut());
        let mut images = vec![VK_NULL_HANDLE; count as usize];
        vk_check(
            (f.vkGetSwapchainImagesKHR)(dev, handle, &mut count, images.as_mut_ptr()),
            "vkGetSwapchainImagesKHR",
        )?;
        let mut views = Vec::with_capacity(images.len());
        for image in &images {
            let view_info = VkImageViewCreateInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                image: *image,
                viewType: VK_IMAGE_VIEW_TYPE_2D,
                format: format.format,
                components: [0, 0, 0, 0],
                subresourceRange: VkImageSubresourceRange {
                    aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                    baseMipLevel: 0,
                    levelCount: 1,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
            };
            let mut view = VK_NULL_HANDLE;
            vk_check(
                (f.vkCreateImageView)(dev, &view_info, ptr::null(), &mut view),
                "vkCreateImageView",
            )?;
            views.push(view);
        }
        let sem_info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut present_semaphores = Vec::with_capacity(views.len());
        for _ in 0..views.len() {
            let mut sem = VK_NULL_HANDLE;
            vk_check(
                (f.vkCreateSemaphore)(dev, &sem_info, ptr::null(), &mut sem),
                "vkCreateSemaphore(present)",
            )?;
            present_semaphores.push(sem);
        }
        self.present_semaphores = present_semaphores;
        self.swapchain = Some(Swapchain {
            handle,
            images,
            views,
            framebuffers: Vec::new(),
            extent,
            format: format.format,
            backdrop_capable,
        });
        self.extent = extent;
        Ok(())
    }

    /// Recreate the per-frame acquire semaphores and fences. Any frame that failed after
    /// `vkAcquireNextImageKHR` leaves its semaphore signalled; recreating them during a
    /// swapchain rebuild prevents the next acquire from reusing a signalled semaphore.
    pub(super) unsafe fn reset_frame_sync(&mut self) -> Result<(), String> {
        let f = self.device_fns;
        let dev = self.device;
        for i in 0..FRAMES_IN_FLIGHT {
            if self.fences[i] != VK_NULL_HANDLE {
                (f.vkDestroyFence)(dev, self.fences[i], ptr::null());
                self.fences[i] = VK_NULL_HANDLE;
            }
            if self.image_available[i] != VK_NULL_HANDLE {
                (f.vkDestroySemaphore)(dev, self.image_available[i], ptr::null());
                self.image_available[i] = VK_NULL_HANDLE;
            }
        }
        let sem = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let fence = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: VK_FENCE_CREATE_SIGNALED_BIT,
        };
        for i in 0..FRAMES_IN_FLIGHT {
            vk_check(
                (f.vkCreateSemaphore)(dev, &sem, ptr::null(), &mut self.image_available[i]),
                "vkCreateSemaphore",
            )?;
            vk_check(
                (f.vkCreateFence)(dev, &fence, ptr::null(), &mut self.fences[i]),
                "vkCreateFence",
            )?;
        }
        Ok(())
    }

    pub(super) unsafe fn destroy_swapchain(&mut self) {
        let f = self.device_fns;
        for sem in self.present_semaphores.drain(..) {
            (f.vkDestroySemaphore)(self.device, sem, ptr::null());
        }
        if let Some(mut sc) = self.swapchain.take() {
            for fb in sc.framebuffers.drain(..) {
                (f.vkDestroyFramebuffer)(self.device, fb, ptr::null());
            }
            for view in sc.views.drain(..) {
                (f.vkDestroyImageView)(self.device, view, ptr::null());
            }
            (f.vkDestroySwapchainKHR)(self.device, sc.handle, ptr::null());
        }
    }

    pub(super) unsafe fn create_render_pass(&mut self) -> Result<(), String> {
        // The pass always leaves the target in COLOR_ATTACHMENT_OPTIMAL: a
        // backdrop marker may end and resume rendering mid-command-buffer, and
        // the final present/copy transition is issued explicitly afterwards.
        let format = if let Some(target) = &self.offscreen {
            target.format
        } else {
            self.swapchain
                .as_ref()
                .ok_or_else(|| "E_UI_VULKAN: swapchain missing".to_string())?
                .format
        };
        let attachment = VkAttachmentDescription {
            flags: 0,
            format,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        let color_ref = VkAttachmentReference {
            attachment: 0,
            layout: 2,
        };
        let subpass = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: ptr::null(),
            colorAttachmentCount: 1,
            pColorAttachments: &color_ref,
            pResolveAttachments: ptr::null(),
            pDepthStencilAttachment: ptr::null(),
            preserveAttachmentCount: 0,
            pPreserveAttachments: ptr::null(),
        };
        let dependency = VkSubpassDependency {
            srcSubpass: VK_SUBPASS_EXTERNAL,
            dstSubpass: 0,
            srcStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            dstStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            // Keep this dependency identical to `post_render_pass` so a
            // framebuffer created against the main pass stays compatible with
            // the `LOAD` resume pass used after a backdrop snapshot.
            srcAccessMask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dstAccessMask: VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
                | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dependencyFlags: 0,
        };
        let info = VkRenderPassCreateInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            attachmentCount: 1,
            pAttachments: &attachment,
            subpassCount: 1,
            pSubpasses: &subpass,
            dependencyCount: 1,
            pDependencies: &dependency,
        };
        vk_check(
            (self.device_fns.vkCreateRenderPass)(
                self.device,
                &info,
                ptr::null(),
                &mut self.render_pass,
            ),
            "vkCreateRenderPass",
        )
    }

    pub(super) unsafe fn create_framebuffers(&mut self) -> Result<(), String> {
        let f = self.device_fns;
        if let Some(target) = self.offscreen.as_ref() {
            let (view, extent) = (target.view, target.extent);
            let info = VkFramebufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                renderPass: self.render_pass,
                attachmentCount: 1,
                pAttachments: &view,
                width: extent.width,
                height: extent.height,
                layers: 1,
            };
            let mut fb = VK_NULL_HANDLE;
            vk_check(
                (f.vkCreateFramebuffer)(self.device, &info, ptr::null(), &mut fb),
                "vkCreateFramebuffer(offscreen)",
            )?;
            let target = self
                .offscreen
                .as_mut()
                .ok_or_else(|| "E_UI_VULKAN: offscreen target missing".to_string())?;
            target.framebuffer = fb;
            return Ok(());
        }
        let sc = self
            .swapchain
            .as_mut()
            .ok_or_else(|| "E_UI_VULKAN: swapchain missing".to_string())?;
        sc.framebuffers.clear();
        for view in &sc.views {
            let info = VkFramebufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                renderPass: self.render_pass,
                attachmentCount: 1,
                pAttachments: view,
                width: sc.extent.width,
                height: sc.extent.height,
                layers: 1,
            };
            let mut fb = VK_NULL_HANDLE;
            vk_check(
                (f.vkCreateFramebuffer)(self.device, &info, ptr::null(), &mut fb),
                "vkCreateFramebuffer",
            )?;
            sc.framebuffers.push(fb);
        }
        Ok(())
    }

    pub(super) unsafe fn create_atlas(&self, width: u32, height: u32, pixels: &[u8]) -> Result<Atlas, String> {
        self.create_atlas_ex(
            width,
            height,
            1,
            VK_FORMAT_R8_UNORM,
            VK_IMAGE_VIEW_TYPE_2D,
            pixels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn create_atlas_ex(
        &self,
        width: u32,
        height: u32,
        layers: u32,
        format: u32,
        view_type: u32,
        pixels: &[u8],
    ) -> Result<Atlas, String> {
        let f = self.device_fns;
        let dev = self.device;
        let width = width.max(1);
        let height = height.max(1);
        let layers = layers.max(1);
        let image_info = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            imageType: VK_IMAGE_TYPE_2D,
            format,
            extent: VkExtent3D {
                width,
                height,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: layers,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: VkImage = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateImage)(dev, &image_info, ptr::null(), &mut image),
            "vkCreateImage",
        )?;
        let mut req: VkMemoryRequirements = std::mem::zeroed();
        (f.vkGetImageMemoryRequirements)(dev, image, &mut req);
        let ty = find_memory_type(
            &self.memory_props,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )
        .ok_or_else(|| {
            "E_UI_VULKAN: no device-local memory type for the glyph atlas".to_string()
        })?;
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: ty,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        vk_check(
            (f.vkAllocateMemory)(dev, &alloc, ptr::null(), &mut memory),
            "vkAllocateMemory",
        )?;
        vk_check(
            (f.vkBindImageMemory)(dev, image, memory, 0),
            "vkBindImageMemory",
        )?;

        let staging = create_host_buffer(
            &f,
            dev,
            &self.memory_props,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            pixels.len().max(16),
        )?;
        upload_host_buffer(&staging, pixels)?;

        let cb_info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: self.command_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cb: VkCommandBuffer = ptr::null_mut();
        vk_check(
            (f.vkAllocateCommandBuffers)(dev, &cb_info, &mut cb),
            "vkAllocateCommandBuffers",
        )?;
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        vk_check((f.vkBeginCommandBuffer)(cb, &begin), "vkBeginCommandBuffer")?;

        let range = VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: layers,
        };
        let to_transfer = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: 0,
            dstAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            newLayout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            srcQueueFamilyIndex: u32::MAX,
            dstQueueFamilyIndex: u32::MAX,
            image,
            subresourceRange: range,
        };
        (f.vkCmdPipelineBarrier)(
            cb,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &to_transfer,
        );
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: layers,
            },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D {
                width,
                height,
                depth: 1,
            },
        };
        (f.vkCmdCopyBufferToImage)(
            cb,
            staging.handle,
            image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &region,
        );
        let to_shader = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT,
            oldLayout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            newLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            srcQueueFamilyIndex: u32::MAX,
            dstQueueFamilyIndex: u32::MAX,
            image,
            subresourceRange: range,
        };
        (f.vkCmdPipelineBarrier)(
            cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &to_shader,
        );
        vk_check((f.vkEndCommandBuffer)(cb), "vkEndCommandBuffer")?;
        let submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &cb,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        vk_check(
            (f.vkQueueSubmit)(self.queue, 1, &submit, VK_NULL_HANDLE),
            "vkQueueSubmit(atlas)",
        )?;
        vk_check((f.vkQueueWaitIdle)(self.queue), "vkQueueWaitIdle(atlas)")?;
        let mut staging = staging;
        destroy_host_buffer(&f, dev, &mut staging);

        let view_info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            image,
            viewType: view_type,
            format,
            components: [0, 0, 0, 0],
            subresourceRange: range,
        };
        let mut view: VkImageView = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateImageView)(dev, &view_info, ptr::null(), &mut view),
            "vkCreateImageView(atlas)",
        )?;
        let sampler_info = VkSamplerCreateInfo {
            sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            magFilter: VK_FILTER_LINEAR,
            minFilter: VK_FILTER_LINEAR,
            mipmapMode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
            addressModeU: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            addressModeV: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            addressModeW: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            mipLodBias: 0.0,
            anisotropyEnable: 0,
            maxAnisotropy: 1.0,
            compareEnable: 0,
            compareOp: VK_COMPARE_OP_NEVER,
            minLod: 0.0,
            maxLod: 0.0,
            borderColor: VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
            unnormalizedCoordinates: 0,
        };
        let mut sampler: VkSampler = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateSampler)(dev, &sampler_info, ptr::null(), &mut sampler),
            "vkCreateSampler",
        )?;
        Ok(Atlas {
            image,
            memory,
            view,
            sampler,
            width,
            height,
            layers,
        })
    }

    pub(super) unsafe fn destroy_atlas(&self, atlas: &mut Atlas) {
        let f = self.device_fns;
        let dev = self.device;
        (f.vkDestroySampler)(dev, atlas.sampler, ptr::null());
        (f.vkDestroyImageView)(dev, atlas.view, ptr::null());
        (f.vkDestroyImage)(dev, atlas.image, ptr::null());
        (f.vkFreeMemory)(dev, atlas.memory, ptr::null());
        atlas.sampler = VK_NULL_HANDLE;
        atlas.view = VK_NULL_HANDLE;
        atlas.image = VK_NULL_HANDLE;
        atlas.memory = VK_NULL_HANDLE;
    }

    /// Stage new pixels into an existing atlas image without recreating it.
    ///
    /// The image is transitioned out of `SHADER_READ_ONLY_OPTIMAL` and back, so
    /// callers must have drained GPU work (see [`Self::update_atlas`]).
    pub(super) unsafe fn upload_atlas_pixels(
        &self,
        atlas: &Atlas,
        pixels: &[u8],
        layers: u32,
    ) -> Result<(), String> {
        let f = self.device_fns;
        let dev = self.device;
        let mut staging = create_host_buffer(
            &f,
            dev,
            &self.memory_props,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            pixels.len().max(16),
        )?;
        upload_host_buffer(&staging, pixels)?;
        let cb_info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: self.command_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cb: VkCommandBuffer = ptr::null_mut();
        vk_check(
            (f.vkAllocateCommandBuffers)(dev, &cb_info, &mut cb),
            "vkAllocateCommandBuffers(atlas)",
        )?;
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: ptr::null(),
        };
        vk_check(
            (f.vkBeginCommandBuffer)(cb, &begin),
            "vkBeginCommandBuffer(atlas)",
        )?;
        let range = VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: layers,
        };
        let to_transfer = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_READ_BIT,
            dstAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            oldLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            newLayout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            srcQueueFamilyIndex: u32::MAX,
            dstQueueFamilyIndex: u32::MAX,
            image: atlas.image,
            subresourceRange: range,
        };
        (f.vkCmdPipelineBarrier)(
            cb,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &to_transfer,
        );
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: layers,
            },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D {
                width: atlas.width,
                height: atlas.height,
                depth: 1,
            },
        };
        (f.vkCmdCopyBufferToImage)(
            cb,
            staging.handle,
            atlas.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &region,
        );
        let to_shader = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT,
            oldLayout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            newLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            srcQueueFamilyIndex: u32::MAX,
            dstQueueFamilyIndex: u32::MAX,
            image: atlas.image,
            subresourceRange: range,
        };
        (f.vkCmdPipelineBarrier)(
            cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &to_shader,
        );
        vk_check((f.vkEndCommandBuffer)(cb), "vkEndCommandBuffer(atlas)")?;
        let submit = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &cb,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        vk_check(
            (f.vkQueueSubmit)(self.queue, 1, &submit, VK_NULL_HANDLE),
            "vkQueueSubmit(atlas upload)",
        )?;
        vk_check(
            (f.vkQueueWaitIdle)(self.queue),
            "vkQueueWaitIdle(atlas upload)",
        )?;
        destroy_host_buffer(&f, dev, &mut staging);
        Ok(())
    }

    /// Re-upload the CPU glyph atlas after runtime fallback packing changed it.
    ///
    /// Called from the window loop, never from inside a frame: GPU work is
    /// drained first because in-flight command buffers may still sample the
    /// old texture. Dimensions are immutable on a `VkImage`, so a grown atlas
    /// recreates image/view/sampler and rewrites every descriptor set; a
    /// same-size update stages the pixels into the existing image.
    pub fn update_atlas(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
        if !self.initialized {
            return Err("E_UI_VULKAN: renderer is not initialized".to_string());
        }
        let width = atlas.width.max(1);
        let height = atlas.height.max(1);
        let needed = width as usize * height as usize;
        if atlas.pixels.len() < needed {
            return Err(format!(
                "E_UI_VULKAN: glyph atlas has {} bytes for {width}x{height}",
                atlas.pixels.len()
            ));
        }
        unsafe {
            vk_check(
                (self.device_fns.vkDeviceWaitIdle)(self.device),
                "vkDeviceWaitIdle(atlas update)",
            )?;
            let same = self
                .atlas
                .as_ref()
                .map(|a| a.width == width && a.height == height)
                .unwrap_or(false);
            self.atlas_revision = self.atlas_revision.wrapping_add(1);
            if same {
                let existing = self
                    .atlas
                    .as_ref()
                    .ok_or_else(|| "E_UI_VULKAN: atlas missing".to_string())?;
                self.upload_atlas_pixels(existing, &atlas.pixels, 1)?;
            } else {
                if let Some(mut old) = self.atlas.take() {
                    self.destroy_atlas(&mut old);
                }
                self.atlas = Some(self.create_atlas(width, height, &atlas.pixels)?);
                // The old view/sampler are baked into every descriptor set.
                self.write_descriptors();
            }
        }
        Ok(())
    }

    /// Re-upload the paged RGBA8 colour-emoji atlas (`texture2d_array`).
    ///
    /// Layer count is immutable on a `VkImage`, so a new page recreates the
    /// image/view and rewrites descriptors; same-count updates stage pixels
    /// into the existing array.
    pub fn update_emoji(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
        if !self.initialized {
            return Err("E_UI_VULKAN: renderer is not initialized".to_string());
        }
        let layers = atlas.emoji_page_count();
        if layers == 0 {
            return Ok(());
        }
        let page = sofuu_ui::text::EMOJI_PAGE_SIZE;
        let needed = layers as usize * page as usize * page as usize * 4;
        if atlas.emoji_pixels().len() < needed {
            return Err(format!(
                "E_UI_VULKAN: emoji atlas has {} bytes for {layers} pages",
                atlas.emoji_pixels().len()
            ));
        }
        unsafe {
            vk_check(
                (self.device_fns.vkDeviceWaitIdle)(self.device),
                "vkDeviceWaitIdle(emoji update)",
            )?;
            let same = self
                .emoji_atlas
                .as_ref()
                .map(|a| a.width == page && a.height == page && a.layers == layers)
                .unwrap_or(false);
            if same {
                let existing = self
                    .emoji_atlas
                    .as_ref()
                    .ok_or_else(|| "E_UI_VULKAN: emoji atlas missing".to_string())?;
                self.upload_atlas_pixels(existing, atlas.emoji_pixels(), layers)?;
            } else {
                if let Some(mut old) = self.emoji_atlas.take() {
                    self.destroy_atlas(&mut old);
                }
                self.emoji_atlas = Some(self.create_atlas_ex(
                    page,
                    page,
                    layers,
                    VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                    atlas.emoji_pixels(),
                )?);
                self.write_descriptors();
            }
        }
        Ok(())
    }

    /// Upload all `RGBA8` image/SVG atlas pages (`tex_id = 1 + slice`).
    pub fn update_images(&mut self, atlas: &sofuu_ui::images::ImageAtlas) -> Result<(), String> {
        let pages = atlas.pages();
        if pages.is_empty() {
            self.image_page_count = 0;
            return Ok(());
        }
        let w = pages[0].width;
        let h = pages[0].height;
        let layers = pages.len() as u32;
        let mut flat = Vec::with_capacity(w as usize * h as usize * 4 * pages.len());
        for p in pages {
            if p.width != w || p.height != h {
                return Err("E_GPU_ATLAS_UPLOAD: mismatched image atlas page dimensions".into());
            }
            flat.extend_from_slice(&p.pixels);
        }
        self.atlas_revision = self.atlas_revision.wrapping_add(1);
        unsafe {
            vk_check(
                (self.device_fns.vkDeviceWaitIdle)(self.device),
                "vkDeviceWaitIdle(image update)",
            )?;
            let same = self
                .image_atlas
                .as_ref()
                .map(|a| a.width == w && a.height == h && a.layers == layers)
                .unwrap_or(false);
            if same {
                let existing = self
                    .image_atlas
                    .as_ref()
                    .ok_or_else(|| "E_UI_VULKAN: image atlas missing".to_string())?;
                self.upload_atlas_pixels(existing, &flat, layers)?;
            } else {
                if let Some(mut old) = self.image_atlas.take() {
                    self.destroy_atlas(&mut old);
                }
                self.image_atlas = Some(self.create_atlas_ex(
                    w,
                    h,
                    layers,
                    VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                    &flat,
                )?);
                self.write_descriptors();
            }
        }
        self.image_page_count = layers;
        Ok(())
    }

    pub fn image_page_count(&self) -> u32 {
        self.image_page_count
    }

    /// Whether the window surface currently reports a zero-sized drawable.
    ///
    /// Minimized windows report `currentExtent == 0×0`; rendering would either
    /// fail to acquire or rebuild the swapchain every frame. `false` on
    /// offscreen renderers (no surface).
    pub(super) unsafe fn surface_zero_extent(&self) -> bool {
        if self.surface == VK_NULL_HANDLE {
            return false;
        }
        let mut caps: VkSurfaceCapabilitiesKHR = std::mem::zeroed();
        let ok = (self.instance_fns.vkGetPhysicalDeviceSurfaceCapabilitiesKHR)(
            self.physical,
            self.surface,
            &mut caps,
        );
        ok == VK_SUCCESS && (caps.currentExtent.width == 0 || caps.currentExtent.height == 0)
    }

    pub(super) unsafe fn rebuild_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        if self.surface == VK_NULL_HANDLE {
            return Err(
                "E_UI_VULKAN: platform surface was lost and could not be recreated".to_string(),
            );
        }
        let _ = (self.device_fns.vkDeviceWaitIdle)(self.device);
        self.destroy_backdrop_support();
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
        self.create_swapchain(width, height)?;
        self.create_render_pass()?;
        self.create_framebuffers()?;
        self.create_pipelines()?;
        Ok(())
    }
}
