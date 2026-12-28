//! `vulkan` — pipelines layer of the Vulkan 1.1 renderer.
//!
//! Split from `backend/vulkan.rs` with zero behaviour change (GPU-REL-5).

use super::*;

impl VulkanRenderer {
    pub(super) unsafe fn create_descriptor_layout(&mut self) -> Result<(), String> {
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
                // Declared in both stages; only the fragment stage reads it.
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
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: ptr::null(),
            },
        ];
        let info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            bindingCount: 4,
            pBindings: bindings.as_ptr(),
        };
        vk_check(
            (self.device_fns.vkCreateDescriptorSetLayout)(
                self.device,
                &info,
                ptr::null(),
                &mut self.descriptor_layout,
            ),
            "vkCreateDescriptorSetLayout",
        )?;

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: (FRAMES_IN_FLIGHT * 7 * 2 * 2) as u32,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: (FRAMES_IN_FLIGHT * 7 * 2 * 2) as u32,
            },
        ];
        let pool_info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            maxSets: (FRAMES_IN_FLIGHT * 7 * 2) as u32,
            poolSizeCount: pool_sizes.len() as u32,
            pPoolSizes: pool_sizes.as_ptr(),
        };
        vk_check(
            (self.device_fns.vkCreateDescriptorPool)(
                self.device,
                &pool_info,
                ptr::null(),
                &mut self.descriptor_pool,
            ),
            "vkCreateDescriptorPool",
        )
    }

    pub(super) unsafe fn allocate_descriptor_sets(&mut self) -> Result<(), String> {
        let layouts = [self.descriptor_layout; FRAMES_IN_FLIGHT * 7 * 2];
        let info = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: self.descriptor_pool,
            descriptorSetCount: layouts.len() as u32,
            pSetLayouts: layouts.as_ptr(),
        };
        let mut sets = [VK_NULL_HANDLE; FRAMES_IN_FLIGHT * 7 * 2];
        vk_check(
            (self.device_fns.vkAllocateDescriptorSets)(self.device, &info, sets.as_mut_ptr()),
            "vkAllocateDescriptorSets",
        )?;
        for f in 0..FRAMES_IN_FLIGHT {
            for k in 0..7 {
                self.descriptor_sets[f][k] = sets[f * 7 + k];
                self.strip_descriptor_sets[f][k] = sets[FRAMES_IN_FLIGHT * 7 + f * 7 + k];
            }
        }
        Ok(())
    }

    pub(super) unsafe fn write_descriptors(&mut self) {
        for frame in 0..FRAMES_IN_FLIGHT {
            self.write_frame_descriptors(frame);
        }
    }

    /// Rewrite one frame slot's descriptor sets.
    ///
    /// Each slot points exclusively at that slot's buffers, so this is safe to
    /// call for `frame` while another slot's command buffer is still in flight
    /// (they never share a descriptor set or buffer).
    pub(super) unsafe fn write_frame_descriptors(&mut self, frame: usize) {
        let (atlas, icon_atlas, emoji_atlas, image_atlas) =
            match (&self.atlas, &self.icon_atlas, &self.emoji_atlas, &self.image_atlas) {
                (Some(a), Some(i), Some(e), Some(im)) => (a, i, e, im),
                _ => return,
            };
        let app_buffers = self.frames[frame];
        let strip_buffers = self.strip_frames[frame];
        let app_sets = self.descriptor_sets[frame];
        let strip_sets = self.strip_descriptor_sets[frame];
        let image_info = VkDescriptorImageInfo {
            sampler: atlas.sampler,
            imageView: atlas.view,
            imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let icon_image_info = VkDescriptorImageInfo {
            sampler: icon_atlas.sampler,
            imageView: icon_atlas.view,
            imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let emoji_image_info = VkDescriptorImageInfo {
            sampler: emoji_atlas.sampler,
            imageView: emoji_atlas.view,
            imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let sprite_image_info = VkDescriptorImageInfo {
            sampler: image_atlas.sampler,
            imageView: image_atlas.view,
            imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        for (buffers, sets) in [(&app_buffers, &app_sets), (&strip_buffers, &strip_sets)] {
            let mut buffer_infos: Vec<VkDescriptorBufferInfo> = Vec::with_capacity(8);
            for buffer in [
                buffers.quads.handle,
                buffers.ribbons.handle,
                buffers.strokes.handle,
                buffers.glyphs.handle,
                buffers.icons.handle,
                buffers.effects.handle,
                buffers.particles.handle,
                buffers.clips.handle,
            ] {
                buffer_infos.push(VkDescriptorBufferInfo {
                    buffer,
                    offset: 0,
                    range: VK_WHOLE_SIZE,
                });
            }
            let mut writes: Vec<VkWriteDescriptorSet> = Vec::with_capacity(7 * 4);
            // Sets 0..=5 mirror the six pipelines (quads, ribbons, strokes, glyphs, effects,
            // particles). Set 6 is the sprite variant: glyph instances sampling the icon atlas.
            // `buffer_infos` stores the icon buffer at index 4 (between glyphs and effects), so
            // the effect/particle/icon buffers are remapped explicitly.
            for (set_index, set) in sets.iter().enumerate().take(7) {
                let set = *set;
                let instance_index = match set_index {
                    4 => 5, // effects
                    5 => 6, // particles
                    6 => 4, // icon glyphs
                    other => other,
                };
                let sampler_info = if set_index == 6 {
                    &icon_image_info
                } else {
                    &image_info
                };
                writes.push(VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: set,
                    dstBinding: 0,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pImageInfo: ptr::null(),
                    pBufferInfo: &buffer_infos[instance_index],
                    pTexelBufferView: ptr::null(),
                });
                writes.push(VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: set,
                    dstBinding: 1,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pImageInfo: ptr::null(),
                    pBufferInfo: &buffer_infos[7],
                    pTexelBufferView: ptr::null(),
                });
                writes.push(VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: set,
                    dstBinding: 2,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo: sampler_info,
                    pBufferInfo: ptr::null(),
                    pTexelBufferView: ptr::null(),
                });
                writes.push(VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: set,
                    dstBinding: 3,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo: if set_index == 6 {
                        &sprite_image_info
                    } else {
                        &emoji_image_info
                    },
                    pBufferInfo: ptr::null(),
                    pTexelBufferView: ptr::null(),
                });
            }
            (self.device_fns.vkUpdateDescriptorSets)(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }
        self.write_backdrop_frame_descriptors(frame);
    }

    pub(super) unsafe fn create_pipelines(&mut self) -> Result<(), String> {
        let f = self.device_fns;
        let dev = self.device;
        let push = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            offset: 0,
            size: std::mem::size_of::<PushConstants>() as u32,
        };
        let layout_info = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &self.descriptor_layout,
            pushConstantRangeCount: 1,
            pPushConstantRanges: &push,
        };
        vk_check(
            (f.vkCreatePipelineLayout)(dev, &layout_info, ptr::null(), &mut self.pipeline_layout),
            "vkCreatePipelineLayout",
        )?;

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
        let attachment_blend = VkPipelineColorBlendAttachmentState {
            blendEnable: 1,
            srcColorBlendFactor: VK_BLEND_FACTOR_ONE,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_RGBA_BIT,
        };
        let blend = VkPipelineColorBlendStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            logicOpEnable: 0,
            logicOp: 0,
            attachmentCount: 1,
            pAttachments: &attachment_blend,
            blendConstants: [0.0; 4],
        };

        let entry = c"main";
        for (slot, (vert, frag)) in [
            (0usize, (SHADER_QUAD_VERT, SHADER_QUAD_FRAG)),
            (1, (SHADER_RIBBON_VERT, SHADER_RIBBON_FRAG)),
            (2, (SHADER_STROKE_VERT, SHADER_STROKE_FRAG)),
            (3, (SHADER_GLYPH_VERT, SHADER_GLYPH_FRAG)),
            (4, (SHADER_EFFECT_VERT, SHADER_EFFECT_FRAG)),
            (5, (SHADER_PARTICLE_VERT, SHADER_PARTICLE_FRAG)),
            (6, (SHADER_SPRITE_VERT, SHADER_SPRITE_FRAG)),
        ] {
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
                pColorBlendState: &blend,
                pDynamicState: &dynamic,
                layout: self.pipeline_layout,
                renderPass: self.render_pass,
                subpass: 0,
                basePipelineHandle: VK_NULL_HANDLE,
                basePipelineIndex: -1,
            };
            let result = (f.vkCreateGraphicsPipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &info,
                ptr::null(),
                &mut self.pipelines[slot],
            );
            (f.vkDestroyShaderModule)(dev, vert_module, ptr::null());
            (f.vkDestroyShaderModule)(dev, frag_module, ptr::null());
            vk_check(result, "vkCreateGraphicsPipelines")?;
        }
        Ok(())
    }

    pub(super) unsafe fn create_shader_module(&self, bytes: &[u8]) -> Result<VkShaderModule, String> {
        if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
            return Err("E_UI_VULKAN: malformed embedded SPIR-V module".to_string());
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: bytes.len(),
            pCode: words.as_ptr(),
        };
        let mut module = VK_NULL_HANDLE;
        vk_check(
            (self.device_fns.vkCreateShaderModule)(self.device, &info, ptr::null(), &mut module),
            "vkCreateShaderModule",
        )?;
        Ok(module)
    }
}
