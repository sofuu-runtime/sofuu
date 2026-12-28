//! `vulkan` — backdrop layer of the Vulkan 1.1 renderer.
//!
//! Split from `backend/vulkan.rs` with zero behaviour change (GPU-REL-5).

use super::*;

impl VulkanRenderer {
    // ── Backdrop blur (REM2) ───────────────────────────────────────────────

    /// Cache hits vs. misses for static-background backdrop reuse.
    pub fn blur_cache_stats(&self) -> (u64, u64) {
        (self.blur_stats.hits, self.blur_stats.misses)
    }

    /// Drop every cached static backdrop blur result (VRAM pressure retry).
    pub fn purge_blur_cache(&mut self) {
        if let Some(support) = self.backdrop.as_mut() {
            for slot in &mut support.slots {
                slot.key = None;
            }
        }
    }

    /// A single-attachment pass used for the half-res Kawase targets and for
    /// resuming the main target after a snapshot.
    pub(super) unsafe fn post_render_pass(&self, format: u32, load: u32) -> Result<VkRenderPass, String> {
        let attachment = VkAttachmentDescription {
            flags: 0,
            format,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: load,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        let color_ref = VkAttachmentReference {
            attachment: 0,
            layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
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
            // Must match `create_render_pass` for render-pass/framebuffer
            // compatibility. `load` still selects the attachment loadOp.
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
        let mut pass = VK_NULL_HANDLE;
        vk_check(
            (self.device_fns.vkCreateRenderPass)(self.device, &info, ptr::null(), &mut pass),
            "vkCreateRenderPass(post)",
        )?;
        Ok(pass)
    }

    pub(super) unsafe fn create_blur_image(
        &self,
        width: u32,
        height: u32,
        format: u32,
        usage: u32,
        render_pass: VkRenderPass,
    ) -> Result<BlurImage, String> {
        let f = self.device_fns;
        let dev = self.device;
        let width = width.max(1);
        let height = height.max(1);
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
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: VkImage = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateImage)(dev, &image_info, ptr::null(), &mut image),
            "vkCreateImage(blur)",
        )?;
        let mut req: VkMemoryRequirements = std::mem::zeroed();
        (f.vkGetImageMemoryRequirements)(dev, image, &mut req);
        let ty = find_memory_type(
            &self.memory_props,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )
        .ok_or_else(|| "E_UI_VULKAN: no device-local memory type for a blur target".to_string())?;
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: ty,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        if let Err(err) = vk_check(
            (f.vkAllocateMemory)(dev, &alloc, ptr::null(), &mut memory),
            "vkAllocateMemory(blur)",
        ) {
            (f.vkDestroyImage)(dev, image, ptr::null());
            return Err(err);
        }
        if let Err(err) = vk_check(
            (f.vkBindImageMemory)(dev, image, memory, 0),
            "vkBindImageMemory(blur)",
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
            "vkCreateImageView(blur)",
        ) {
            (f.vkFreeMemory)(dev, memory, ptr::null());
            (f.vkDestroyImage)(dev, image, ptr::null());
            return Err(err);
        }
        let mut framebuffer: VkFramebuffer = VK_NULL_HANDLE;
        if render_pass != VK_NULL_HANDLE {
            let fb_info = VkFramebufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                renderPass: render_pass,
                attachmentCount: 1,
                pAttachments: &view,
                width,
                height,
                layers: 1,
            };
            if let Err(err) = vk_check(
                (f.vkCreateFramebuffer)(dev, &fb_info, ptr::null(), &mut framebuffer),
                "vkCreateFramebuffer(blur)",
            ) {
                (f.vkDestroyImageView)(dev, view, ptr::null());
                (f.vkFreeMemory)(dev, memory, ptr::null());
                (f.vkDestroyImage)(dev, image, ptr::null());
                return Err(err);
            }
        }
        Ok(BlurImage {
            image,
            memory,
            view,
            framebuffer,
            extent: VkExtent2D { width, height },
            layout: VK_IMAGE_LAYOUT_UNDEFINED,
        })
    }

    pub(super) unsafe fn destroy_blur_image(&self, img: &mut BlurImage) {
        let f = self.device_fns;
        let dev = self.device;
        if img.framebuffer != VK_NULL_HANDLE {
            (f.vkDestroyFramebuffer)(dev, img.framebuffer, ptr::null());
            img.framebuffer = VK_NULL_HANDLE;
        }
        if img.view != VK_NULL_HANDLE {
            (f.vkDestroyImageView)(dev, img.view, ptr::null());
            img.view = VK_NULL_HANDLE;
        }
        if img.image != VK_NULL_HANDLE {
            (f.vkDestroyImage)(dev, img.image, ptr::null());
            img.image = VK_NULL_HANDLE;
        }
        if img.memory != VK_NULL_HANDLE {
            (f.vkFreeMemory)(dev, img.memory, ptr::null());
            img.memory = VK_NULL_HANDLE;
        }
    }

    pub(super) unsafe fn destroy_backdrop_support(&mut self) {
        let Some(mut support) = self.backdrop.take() else {
            return;
        };
        let f = self.device_fns;
        let dev = self.device;
        for slot in &mut support.slots {
            self.destroy_blur_image(&mut slot.snapshot);
            self.destroy_blur_image(&mut slot.blur_a);
            self.destroy_blur_image(&mut slot.blur_b);
        }
        if support.backdrop_pipeline != VK_NULL_HANDLE {
            (f.vkDestroyPipeline)(dev, support.backdrop_pipeline, ptr::null());
        }
        if support.blur_pipeline != VK_NULL_HANDLE {
            (f.vkDestroyPipeline)(dev, support.blur_pipeline, ptr::null());
        }
        if support.sampler != VK_NULL_HANDLE {
            (f.vkDestroySampler)(dev, support.sampler, ptr::null());
        }
        if support.descriptor_pool != VK_NULL_HANDLE {
            (f.vkDestroyDescriptorPool)(dev, support.descriptor_pool, ptr::null());
        }
        if support.pipeline_layout != VK_NULL_HANDLE {
            (f.vkDestroyPipelineLayout)(dev, support.pipeline_layout, ptr::null());
        }
        if support.descriptor_layout != VK_NULL_HANDLE {
            (f.vkDestroyDescriptorSetLayout)(dev, support.descriptor_layout, ptr::null());
        }
        if support.resume_pass != VK_NULL_HANDLE {
            (f.vkDestroyRenderPass)(dev, support.resume_pass, ptr::null());
        }
        if support.blur_pass != VK_NULL_HANDLE {
            (f.vkDestroyRenderPass)(dev, support.blur_pass, ptr::null());
        }
    }

    /// Allocate the snapshot + half-res pairs, descriptor sets, render passes
    /// and both post pipelines for the current target extent/format.
    pub(super) unsafe fn ensure_backdrop_support(&mut self, format: u32) -> Result<(), String> {
        let extent = self.extent;
        if let Some(b) = &self.backdrop {
            if b.extent.width == extent.width
                && b.extent.height == extent.height
                && b.target_format == format
            {
                return Ok(());
            }
        }
        self.destroy_backdrop_support();

        let f = self.device_fns;
        let dev = self.device;
        let blur_pass =
            self.post_render_pass(VK_FORMAT_R8G8B8A8_UNORM, VK_ATTACHMENT_LOAD_OP_DONT_CARE)?;
        let resume_pass = self.post_render_pass(format, VK_ATTACHMENT_LOAD_OP_LOAD)?;

        // Post descriptor layout: instance/clip SSBOs + one sampled image.
        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_VERTEX_BIT,
                pImmutableSamplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: ptr::null(),
            },
        ];
        let layout_info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut descriptor_layout = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateDescriptorSetLayout)(dev, &layout_info, ptr::null(), &mut descriptor_layout),
            "vkCreateDescriptorSetLayout(post)",
        )?;

        let sets_per_frame = MAX_CACHED_BACKDROPS * 5;
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: (FRAMES_IN_FLIGHT * sets_per_frame * 2) as u32,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: (FRAMES_IN_FLIGHT * sets_per_frame) as u32,
            },
        ];
        let pool_info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            maxSets: (FRAMES_IN_FLIGHT * sets_per_frame) as u32,
            poolSizeCount: pool_sizes.len() as u32,
            pPoolSizes: pool_sizes.as_ptr(),
        };
        let mut descriptor_pool = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateDescriptorPool)(dev, &pool_info, ptr::null(), &mut descriptor_pool),
            "vkCreateDescriptorPool(post)",
        )?;

        let push = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            offset: 0,
            size: std::mem::size_of::<PostPush>() as u32,
        };
        let pipeline_layout_info = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &descriptor_layout,
            pushConstantRangeCount: 1,
            pPushConstantRanges: &push,
        };
        let mut pipeline_layout = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreatePipelineLayout)(
                dev,
                &pipeline_layout_info,
                ptr::null(),
                &mut pipeline_layout,
            ),
            "vkCreatePipelineLayout(post)",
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
        let mut sampler = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateSampler)(dev, &sampler_info, ptr::null(), &mut sampler),
            "vkCreateSampler(blur)",
        )?;

        let mut slots = Vec::with_capacity(MAX_CACHED_BACKDROPS);
        let hw = extent.width.div_ceil(2).max(1);
        let hh = extent.height.div_ceil(2).max(1);
        for _ in 0..MAX_CACHED_BACKDROPS {
            let snapshot = self.create_blur_image(
                extent.width,
                extent.height,
                format,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_NULL_HANDLE,
            )?;
            let blur_a = self.create_blur_image(
                hw,
                hh,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                blur_pass,
            )?;
            let blur_b = self.create_blur_image(
                hw,
                hh,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                blur_pass,
            )?;
            slots.push(BackdropSlot {
                snapshot,
                blur_a,
                blur_b,
                blur_sets: [[VK_NULL_HANDLE; 3]; FRAMES_IN_FLIGHT],
                composite_sets: [[VK_NULL_HANDLE; 2]; FRAMES_IN_FLIGHT],
                key: None,
                last_used: 0,
            });
        }

        let set_count = FRAMES_IN_FLIGHT * sets_per_frame;
        let layouts = vec![descriptor_layout; set_count];
        let alloc_info = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: descriptor_pool,
            descriptorSetCount: set_count as u32,
            pSetLayouts: layouts.as_ptr(),
        };
        let mut sets = vec![VK_NULL_HANDLE; set_count];
        vk_check(
            (f.vkAllocateDescriptorSets)(dev, &alloc_info, sets.as_mut_ptr()),
            "vkAllocateDescriptorSets(post)",
        )?;
        for frame in 0..FRAMES_IN_FLIGHT {
            for (slot_index, slot) in slots.iter_mut().enumerate() {
                let base = (frame * MAX_CACHED_BACKDROPS + slot_index) * 5;
                slot.blur_sets[frame] = [sets[base], sets[base + 1], sets[base + 2]];
                slot.composite_sets[frame] = [sets[base + 3], sets[base + 4]];
            }
        }

        // Both pipelines share the vertex-input/raster/blend scaffolding.
        let dynamic_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dynamic = VkPipelineDynamicStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            dynamicStateCount: dynamic_states.len() as u32,
            pDynamicStates: dynamic_states.as_ptr(),
        };
        let vertex_input = VkPipelineVertexInputStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            vertexBindingDescriptionCount: 0,
            pVertexBindingDescriptions: ptr::null(),
            vertexAttributeDescriptionCount: 0,
            pVertexAttributeDescriptions: ptr::null(),
        };
        let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
            primitiveRestartEnable: 0,
        };
        let viewport_state = VkPipelineViewportStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            viewportCount: 1,
            pViewports: ptr::null(),
            scissorCount: 1,
            pScissors: ptr::null(),
        };
        let raster = VkPipelineRasterizationStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            depthClampEnable: 0,
            rasterizerDiscardEnable: 0,
            polygonMode: VK_POLYGON_MODE_FILL,
            cullMode: VK_CULL_MODE_NONE,
            frontFace: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depthBiasEnable: 0,
            depthBiasConstantFactor: 0.0,
            depthBiasClamp: 0.0,
            depthBiasSlopeFactor: 0.0,
            lineWidth: 1.0,
        };
        let multisample = VkPipelineMultisampleStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            rasterizationSamples: VK_SAMPLE_COUNT_1_BIT,
            sampleShadingEnable: 0,
            minSampleShading: 1.0,
            pSampleMask: ptr::null(),
            alphaToCoverageEnable: 0,
            alphaToOneEnable: 0,
        };
        let blend = VkPipelineColorBlendStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            logicOpEnable: 0,
            logicOp: 0,
            attachmentCount: 1,
            pAttachments: ptr::null(),
            blendConstants: [0.0; 4],
        };
        let premultiplied = VkPipelineColorBlendAttachmentState {
            blendEnable: 1,
            srcColorBlendFactor: VK_BLEND_FACTOR_ONE,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_RGBA_BIT,
        };
        let overwrite = VkPipelineColorBlendAttachmentState {
            blendEnable: 0,
            ..premultiplied
        };
        let entry = c"main";
        let build = |vert: &[u8],
                     frag: &[u8],
                     pass: VkRenderPass,
                     attachment: &VkPipelineColorBlendAttachmentState,
                     target: &mut VkPipeline|
         -> Result<(), String> {
            let vert_module = self.create_shader_module(vert)?;
            let frag_module = self.create_shader_module(frag)?;
            let stages = [
                VkPipelineShaderStageCreateInfo {
                    sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: vert_module,
                    pName: entry.as_ptr(),
                    pSpecializationInfo: ptr::null(),
                },
                VkPipelineShaderStageCreateInfo {
                    sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                    module: frag_module,
                    pName: entry.as_ptr(),
                    pSpecializationInfo: ptr::null(),
                },
            ];
            let blend_state = VkPipelineColorBlendStateCreateInfo {
                attachmentCount: 1,
                pAttachments: attachment,
                ..blend
            };
            let info = VkGraphicsPipelineCreateInfo {
                sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stageCount: 2,
                pStages: stages.as_ptr(),
                pVertexInputState: &vertex_input,
                pInputAssemblyState: &input_assembly,
                pTessellationState: ptr::null(),
                pViewportState: &viewport_state,
                pRasterizationState: &raster,
                pMultisampleState: &multisample,
                pDepthStencilState: ptr::null(),
                pColorBlendState: &blend_state,
                pDynamicState: &dynamic,
                layout: pipeline_layout,
                renderPass: pass,
                subpass: 0,
                basePipelineHandle: VK_NULL_HANDLE,
                basePipelineIndex: -1,
            };
            let result =
                (f.vkCreateGraphicsPipelines)(dev, VK_NULL_HANDLE, 1, &info, ptr::null(), target);
            (f.vkDestroyShaderModule)(dev, vert_module, ptr::null());
            (f.vkDestroyShaderModule)(dev, frag_module, ptr::null());
            vk_check(result, "vkCreateGraphicsPipelines(post)")
        };

        let mut backdrop_pipeline = VK_NULL_HANDLE;
        build(
            SHADER_BACKDROP_VERT,
            SHADER_BACKDROP_FRAG,
            resume_pass,
            &premultiplied,
            &mut backdrop_pipeline,
        )?;
        let mut blur_pipeline = VK_NULL_HANDLE;
        build(
            SHADER_BLUR_VERT,
            SHADER_BLUR_FRAG,
            blur_pass,
            &overwrite,
            &mut blur_pipeline,
        )?;

        self.backdrop = Some(BackdropSupport {
            extent,
            target_format: format,
            slots,
            blur_pass,
            resume_pass,
            descriptor_layout,
            pipeline_layout,
            descriptor_pool,
            backdrop_pipeline,
            blur_pipeline,
            sampler,
            clock: 0,
        });
        for frame in 0..FRAMES_IN_FLIGHT {
            self.write_backdrop_frame_descriptors(frame);
        }
        Ok(())
    }

    pub(super) unsafe fn write_backdrop_frame_descriptors(&mut self, frame: usize) {
        let Some(support) = &self.backdrop else {
            return;
        };
        if support.slots.is_empty() {
            return;
        }
        let app = self.frames[frame];
        let strip = self.strip_frames[frame];
        // Stable storage: every `VkWriteDescriptorSet` below holds a pointer into
        // this vector until `vkUpdateDescriptorSets` runs.
        let buffer_infos = [
            // The blur shader's binding 0 is a deliberately unused
            // `BlurDummy` array. Bind the always-present clip buffer rather
            // than the lazily allocated particle buffer, whose handle can be
            // VK_NULL_HANDLE on a frame with no particles.
            VkDescriptorBufferInfo {
                buffer: app.clips.handle,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: app.clips.handle,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: app.backdrops.handle,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: strip.backdrops.handle,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: strip.clips.handle,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
        ];
        let mut writes: Vec<VkWriteDescriptorSet> = Vec::new();
        // Descriptor writes borrow image info until `vkUpdateDescriptorSets`
        // runs. Keep every `VkDescriptorImageInfo` in one allocation built up
        // front; per-iteration locals dangle once the loop advances and the
        // driver then reads whatever the stack slot was reused for.
        let mut image_infos: Vec<VkDescriptorImageInfo> =
            Vec::with_capacity(support.slots.len() * 4);
        for slot in &support.slots {
            for image in [&slot.snapshot, &slot.blur_a, &slot.blur_b] {
                image_infos.push(VkDescriptorImageInfo {
                    sampler: support.sampler,
                    imageView: image.view,
                    imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                });
            }
            image_infos.push(VkDescriptorImageInfo {
                sampler: support.sampler,
                imageView: slot.blur_a.view,
                imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            });
        }
        for (slot_index, slot) in support.slots.iter().enumerate() {
            let slot_base = slot_index * 4;
            for pass in 0..3 {
                let set = slot.blur_sets[frame][pass];
                for (binding, buffer_info) in buffer_infos[..2].iter().enumerate() {
                    writes.push(VkWriteDescriptorSet {
                        sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        pNext: ptr::null(),
                        dstSet: set,
                        dstBinding: binding as u32,
                        dstArrayElement: 0,
                        descriptorCount: 1,
                        descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        pImageInfo: ptr::null(),
                        pBufferInfo: buffer_info,
                        pTexelBufferView: ptr::null(),
                    });
                }
                writes.push(VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: set,
                    dstBinding: 2,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo: &image_infos[slot_base + pass],
                    pBufferInfo: ptr::null(),
                    pTexelBufferView: ptr::null(),
                });
            }
            let composite_image = &image_infos[slot_base + 3];
            // Row 0 = app layer (backdrops + clips), row 1 = E6 strip layer.
            // The strip buffers are allocated lazily; never update a descriptor
            // set with a null handle for a layer that is not present.
            for (row, indices) in [(0usize, [2usize, 1usize]), (1, [3, 4])] {
                let set = slot.composite_sets[frame][row];
                if buffer_infos[indices[0]].buffer == VK_NULL_HANDLE
                    || buffer_infos[indices[1]].buffer == VK_NULL_HANDLE
                {
                    continue;
                }
                for (binding, index) in indices.iter().enumerate() {
                    writes.push(VkWriteDescriptorSet {
                        sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        pNext: ptr::null(),
                        dstSet: set,
                        dstBinding: binding as u32,
                        dstArrayElement: 0,
                        descriptorCount: 1,
                        descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        pImageInfo: ptr::null(),
                        pBufferInfo: &buffer_infos[*index],
                        pTexelBufferView: ptr::null(),
                    });
                }
                writes.push(VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: set,
                    dstBinding: 2,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo: composite_image,
                    pBufferInfo: ptr::null(),
                    pTexelBufferView: ptr::null(),
                });
            }
        }
        (self.device_fns.vkUpdateDescriptorSets)(
            self.device,
            writes.len() as u32,
            writes.as_ptr(),
            0,
            ptr::null(),
        );
    }

    /// Transition one image between layouts with matching stage/access masks.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn barrier_image(
        &self,
        cb: VkCommandBuffer,
        image: VkImage,
        old: u32,
        new: u32,
        src_stage: u32,
        dst_stage: u32,
        src_access: u32,
        dst_access: u32,
    ) {
        let range = VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        };
        let barrier = VkImageMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: src_access,
            dstAccessMask: dst_access,
            oldLayout: old,
            newLayout: new,
            srcQueueFamilyIndex: u32::MAX,
            dstQueueFamilyIndex: u32::MAX,
            image,
            subresourceRange: range,
        };
        (self.device_fns.vkCmdPipelineBarrier)(
            cb,
            src_stage,
            dst_stage,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &barrier,
        );
    }

    /// Snapshot the target, run the three half-res Kawase passes and leave the
    /// result in `slot.blur_a` in `SHADER_READ_ONLY_OPTIMAL`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_blur_chain(
        &self,
        cb: VkCommandBuffer,
        slot: &mut BackdropSlot,
        blur_pass: VkRenderPass,
        blur_pipeline: VkPipeline,
        pipeline_layout: VkPipelineLayout,
        target_image: VkImage,
        full: VkExtent2D,
        blur_scale: f32,
        sets: [VkDescriptorSet; 3],
    ) -> Result<(), String> {
        let f = self.device_fns;
        let snapshot = &mut slot.snapshot;
        let blur_a = &mut slot.blur_a;
        let (hw, hh) = (blur_a.extent.width, blur_a.extent.height);

        // Copy the drawable into the full-res snapshot.
        let snap_old = snapshot.layout;
        let (snap_src_stage, snap_src_access) = if snap_old == VK_IMAGE_LAYOUT_UNDEFINED {
            (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0)
        } else {
            (
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
            )
        };
        self.barrier_image(
            cb,
            snapshot.image,
            snap_old,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            snap_src_stage,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            snap_src_access,
            VK_ACCESS_TRANSFER_WRITE_BIT,
        );
        snapshot.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        self.barrier_image(
            cb,
            target_image,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
        );
        let layers = VkImageSubresourceLayers {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            baseArrayLayer: 0,
            layerCount: 1,
        };
        let region = VkImageCopy {
            srcSubresource: layers,
            srcOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: layers,
            dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D {
                width: full.width,
                height: full.height,
                depth: 1,
            },
        };
        (f.vkCmdCopyImage)(
            cb,
            target_image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            snapshot.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &region,
        );
        self.barrier_image(
            cb,
            snapshot.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        );
        snapshot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        self.barrier_image(
            cb,
            target_image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        );

        let viewport = VkViewport {
            x: 0.0,
            y: 0.0,
            width: hw as f32,
            height: hh as f32,
            minDepth: 0.0,
            maxDepth: 1.0,
        };
        let scissor = VkRect2D {
            offset: VkOffset2D { x: 0, y: 0 },
            extent: VkExtent2D {
                width: hw,
                height: hh,
            },
        };
        let passes: [(usize, f32, VkExtent2D); 3] = [
            (0, 0.5 * blur_scale, full),
            (
                1,
                1.5 * blur_scale,
                VkExtent2D {
                    width: hw,
                    height: hh,
                },
            ),
            (
                2,
                2.5 * blur_scale,
                VkExtent2D {
                    width: hw,
                    height: hh,
                },
            ),
        ];
        for (pass, offset, src_extent) in passes {
            let dst = if pass == 1 {
                &mut slot.blur_b
            } else {
                &mut slot.blur_a
            };
            let old = dst.layout;
            let (src_stage, src_access) = if old == VK_IMAGE_LAYOUT_UNDEFINED {
                (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0)
            } else {
                (
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT,
                )
            };
            self.barrier_image(
                cb,
                dst.image,
                old,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                src_stage,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                src_access,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            );
            dst.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            let begin = VkRenderPassBeginInfo {
                sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                pNext: ptr::null(),
                renderPass: blur_pass,
                framebuffer: dst.framebuffer,
                renderArea: scissor,
                clearValueCount: 0,
                pClearValues: ptr::null(),
            };
            (f.vkCmdBeginRenderPass)(cb, &begin, 0);
            (f.vkCmdSetViewport)(cb, 0, 1, &viewport);
            (f.vkCmdSetScissor)(cb, 0, 1, &scissor);
            (f.vkCmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, blur_pipeline);
            (f.vkCmdBindDescriptorSets)(
                cb,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipeline_layout,
                0,
                1,
                &sets[pass],
                0,
                ptr::null(),
            );
            let push = PostPush {
                viewport: [full.width as f32, full.height as f32],
                texel: [
                    1.0 / src_extent.width.max(1) as f32,
                    1.0 / src_extent.height.max(1) as f32,
                ],
                scale: 1.0,
                blur_offset: offset,
                clip_count: 1,
                first_instance: 0,
            };
            (f.vkCmdPushConstants)(
                cb,
                pipeline_layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                std::mem::size_of::<PostPush>() as u32,
                &push as *const PostPush as *const c_void,
            );
            (f.vkCmdDraw)(cb, 4, 1, 0, 0);
            (f.vkCmdEndRenderPass)(cb);

            self.barrier_image(
                cb,
                dst.image,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT,
            );
            dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        Ok(())
    }

    /// End the active pass, blur the drawable, resume it with `LOAD` and draw
    /// the frosted pane through the backpack pipeline.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_backdrop(
        &mut self,
        cb: VkCommandBuffer,
        support: &mut BackdropSupport,
        target_image: VkImage,
        framebuffer: VkFramebuffer,
        frame: usize,
        origin: [i32; 2],
        extent: VkExtent2D,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        icons: &[sofuu_ui::SpriteInstance],
        cmd_index: usize,
        strip: bool,
    ) -> Result<(), String> {
        let cmd = dl.cmds[cmd_index];
        let first = cmd.start as usize;
        let Some(region) = dl.backdrops.get(first) else {
            return Ok(());
        };
        let blur_scale = (region.params[0] / 18.0).clamp(0.5, 3.0);
        let key = crate::backend::backdrop_cache_key(
            uniforms,
            dl,
            icons,
            cmd_index,
            self.extent.width,
            self.extent.height,
            self.atlas_revision,
            blur_scale,
            origin,
        );
        // The backdrop command runs inside the app's main render pass. The
        // blur chain copies the drawable and begins its own passes, so the
        // main pass must be ended first; a `resume_pass` (loadOp=LOAD) is
        // started below before the frosted pane is drawn.
        let f = self.device_fns;
        (f.vkCmdEndRenderPass)(cb);
        support.clock += 1;
        let now = support.clock;
        let mut slot_index = support.slots.iter().position(|s| s.key == Some(key));
        if let Some(index) = slot_index {
            self.blur_stats.hits += 1;
            support.slots[index].last_used = now;
        } else {
            self.blur_stats.misses += 1;
            let index = support
                .slots
                .iter()
                .position(|s| s.key.is_none())
                .or_else(|| {
                    support
                        .slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.last_used)
                        .map(|(i, _)| i)
                })
                .unwrap_or(0);
            let sets = support.slots[index].blur_sets[frame];
            let blur_pass = support.blur_pass;
            let blur_pipeline = support.blur_pipeline;
            let pipeline_layout = support.pipeline_layout;
            self.record_blur_chain(
                cb,
                &mut support.slots[index],
                blur_pass,
                blur_pipeline,
                pipeline_layout,
                target_image,
                self.extent,
                blur_scale,
                sets,
            )?;
            support.slots[index].key = Some(key);
            support.slots[index].last_used = now;
            slot_index = Some(index);
        }
        let index = slot_index.unwrap_or(0);
        let row = usize::from(strip);
        let set = support.slots[index].composite_sets[frame][row];
        let resume_pass = support.resume_pass;
        let pipeline = support.backdrop_pipeline;
        let pipeline_layout = support.pipeline_layout;

        let area = VkRect2D {
            offset: VkOffset2D { x: 0, y: 0 },
            extent,
        };
        let begin = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: ptr::null(),
            renderPass: resume_pass,
            framebuffer,
            renderArea: area,
            clearValueCount: 0,
            pClearValues: ptr::null(),
        };
        (f.vkCmdBeginRenderPass)(cb, &begin, 0);
        let viewport = VkViewport {
            x: origin[0] as f32,
            y: origin[1] as f32,
            width: extent.width as f32,
            height: extent.height as f32,
            minDepth: 0.0,
            maxDepth: 1.0,
        };
        let scissor = VkRect2D {
            offset: VkOffset2D {
                x: origin[0],
                y: origin[1],
            },
            extent,
        };
        (f.vkCmdSetViewport)(cb, 0, 1, &viewport);
        (f.vkCmdSetScissor)(cb, 0, 1, &scissor);
        (f.vkCmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        (f.vkCmdBindDescriptorSets)(
            cb,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout,
            0,
            1,
            &set,
            0,
            ptr::null(),
        );
        let push = PostPush {
            viewport: uniforms.viewport_size,
            texel: [0.0; 2],
            scale: uniforms.scale_factor,
            blur_offset: 0.0,
            clip_count: dl.clips.len().max(1) as u32,
            first_instance: cmd.start,
        };
        (f.vkCmdPushConstants)(
            cb,
            pipeline_layout,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            std::mem::size_of::<PostPush>() as u32,
            &push as *const PostPush as *const c_void,
        );
        (f.vkCmdDraw)(cb, 4, 1, 0, 0);
        Ok(())
    }
}
