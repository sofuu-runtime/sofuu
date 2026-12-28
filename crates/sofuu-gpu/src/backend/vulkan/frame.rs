//! `vulkan` — frame layer of the Vulkan 1.1 renderer.
//!
//! Split from `backend/vulkan.rs` with zero behaviour change (GPU-REL-5).

use super::*;

impl VulkanRenderer {
    /// Grow and upload every per-frame instance buffer, including the 1:1 SDF icon
    /// glyph stream. Returns once the persistently mapped memory is ready for recording.
    ///
    /// `strip` selects the E6 strip buffer row, so app and strip draws can share
    /// one submission without aliasing each other's mapped memory.
    pub(super) unsafe fn upload_frame(
        &mut self,
        dl: &DrawList,
        icon_glyphs: &[sofuu_ui::SpriteInstance],
        frame: usize,
        viewport: [f32; 2],
        strip: bool,
    ) -> Result<(), String> {
        let f = self.device_fns;
        let dev = self.device;
        let mem = self.memory_props;
        let needed = [
            dl.quads.len() * 80,
            dl.ribbons.len() * 48,
            dl.strokes.len() * 48,
            dl.glyphs.len() * 48,
            icon_glyphs.len() * 64,
            dl.effects.len() * 80,
            dl.particles.len() * 32,
            dl.backdrops.len().max(1) * std::mem::size_of::<sofuu_ui::BackdropRegion>(),
            dl.clips.len().max(1) * std::mem::size_of::<ClipRect>(),
        ];
        // Only the selected row is reallocated below. `render` already waited on
        // `self.fences[frame]` before calling us, so this slot's previous submission is
        // complete; the other slots keep their own buffers and descriptor sets and may still
        // be in flight. A device-wide `vkDeviceWaitIdle` here would stall every pipeline for
        // a per-frame buffer resize, so growth is fenced by the frame slot alone.
        let changed = {
            let bufs = if strip {
                &mut self.strip_frames[frame]
            } else {
                &mut self.frames[frame]
            };
            let mut changed = false;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.quads, needed[0])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.ribbons, needed[1])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.strokes, needed[2])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.glyphs, needed[3])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.icons, needed[4])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.effects, needed[5])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.particles, needed[6])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.backdrops, needed[7])?;
            changed |= grow_host_buffer(&f, dev, &mem, &mut bufs.clips, needed[8])?;
            changed
        };
        if changed {
            self.write_frame_descriptors(frame);
        }
        let bufs = if strip {
            &self.strip_frames[frame]
        } else {
            &self.frames[frame]
        };
        upload_host_buffer(&bufs.quads, bytes_of(&dl.quads))?;
        upload_host_buffer(&bufs.ribbons, bytes_of(&dl.ribbons))?;
        upload_host_buffer(&bufs.strokes, bytes_of(&dl.strokes))?;
        upload_host_buffer(&bufs.glyphs, bytes_of(&dl.glyphs))?;
        upload_host_buffer(&bufs.icons, bytes_of(icon_glyphs))?;
        upload_host_buffer(&bufs.effects, bytes_of(&dl.effects))?;
        upload_host_buffer(&bufs.particles, bytes_of(&dl.particles))?;
        upload_host_buffer(&bufs.backdrops, bytes_of(&dl.backdrops))?;
        let mut clip_floats: Vec<f32> = Vec::with_capacity(dl.clips.len().max(1) * 4);
        for c in &dl.clips {
            clip_floats.extend_from_slice(&[c.x, c.y, c.w, c.h]);
        }
        if clip_floats.is_empty() {
            // No clip stack: a clip at the origin would discard the whole frame.
            clip_floats.extend_from_slice(&[0.0, 0.0, viewport[0].max(1.0), viewport[1].max(1.0)]);
        }
        upload_host_buffer(&bufs.clips, bytes_of(&clip_floats))?;
        Ok(())
    }

    /// Begin the swapchain render pass with a full-surface clear.
    pub(super) unsafe fn begin_pass(
        &self,
        cb: VkCommandBuffer,
        extent: VkExtent2D,
        framebuffer: VkFramebuffer,
    ) {
        let f = self.device_fns;
        let clear = VkClearValue {
            color: [0.0, 0.0, 0.0, 0.0],
        };
        let pass = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: ptr::null(),
            renderPass: self.render_pass,
            framebuffer,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent,
            },
            clearValueCount: 1,
            pClearValues: &clear,
        };
        (f.vkCmdBeginRenderPass)(cb, &pass, 0);
    }

    /// Record one logical layer at `origin` (physical pixels, top-left origin)
    /// inside the already-begun render pass.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_layer(
        &mut self,
        cb: VkCommandBuffer,
        target_image: VkImage,
        framebuffer: VkFramebuffer,
        frame: usize,
        origin: [i32; 2],
        extent: VkExtent2D,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        icons: &[sofuu_ui::SpriteInstance],
        strip: bool,
    ) -> Result<(), String> {
        let icon_count = icons.len();
        let format = if let Some(target) = &self.offscreen {
            target.format
        } else {
            self.swapchain.as_ref().map(|s| s.format).unwrap_or(0)
        };
        let backdrop_capable = self.offscreen.is_some()
            || self
                .swapchain
                .as_ref()
                .map(|s| s.backdrop_capable)
                .unwrap_or(false);
        let mut support = if backdrop_capable && dl.cmds.iter().any(|c| c.kind == 7 && c.count > 0)
        {
            self.ensure_backdrop_support(format)?;
            self.backdrop.take()
        } else {
            None
        };
        let f = self.device_fns;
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

        let (glyph_w, glyph_h) = (
            self.atlas.as_ref().map(|a| a.width as f32).unwrap_or(1.0),
            self.atlas.as_ref().map(|a| a.height as f32).unwrap_or(1.0),
        );
        let (icon_w, icon_h) = (
            self.icon_atlas
                .as_ref()
                .map(|a| a.width as f32)
                .unwrap_or(1.0),
            self.icon_atlas
                .as_ref()
                .map(|a| a.height as f32)
                .unwrap_or(1.0),
        );
        let sets: [VkDescriptorSet; 7] = if strip {
            self.strip_descriptor_sets[frame]
        } else {
            self.descriptor_sets[frame]
        };
        let mut push = PushConstants {
            viewport: uniforms.viewport_size,
            atlas: [glyph_w, glyph_h],
            scale: uniforms.scale_factor,
            time: uniforms.time_sec,
            clip_count: dl.clips.len().max(1) as u32,
            base_instance: 0,
        };
        for (cmd_index, cmd) in dl.cmds.iter().enumerate() {
            let kind = cmd.kind as usize;
            if cmd.count == 0 {
                continue;
            }
            if kind == 7 {
                if let Some(support) = support.as_mut() {
                    self.record_backdrop(
                        cb,
                        support,
                        target_image,
                        framebuffer,
                        frame,
                        origin,
                        extent,
                        uniforms,
                        dl,
                        icons,
                        cmd_index,
                        strip,
                    )?;
                    // `record_backdrop` resumes the pass; restore this layer's
                    // dynamic state for the commands that follow.
                    (f.vkCmdSetViewport)(cb, 0, 1, &viewport);
                    (f.vkCmdSetScissor)(cb, 0, 1, &scissor);
                }
                continue;
            }
            if kind > 7 {
                continue;
            }
            // Sprites (kind 4) use dedicated Pipeline 9 (64-byte SpriteInstance,
            // icon_atlas at binding 2, image_atlas array at binding 3).
            let (slot, set_index, max_len) = match kind {
                0 => (0, 0, dl.quads.len()),
                1 => (1, 1, dl.ribbons.len()),
                2 => (2, 2, dl.strokes.len()),
                3 => (3, 3, dl.glyphs.len()),
                4 => (6, 6, icon_count),
                5 => (4, 4, dl.effects.len()),
                _ => (5, 5, dl.particles.len()),
            };
            let start = cmd.start as usize;
            if start >= max_len || start + cmd.count as usize > max_len {
                continue;
            }
            push.base_instance = cmd.start;
            push.atlas = if kind == 4 {
                [icon_w, icon_h]
            } else {
                [glyph_w, glyph_h]
            };
            (f.vkCmdPushConstants)(
                cb,
                self.pipeline_layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                std::mem::size_of::<PushConstants>() as u32,
                &push as *const PushConstants as *const c_void,
            );
            (f.vkCmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipelines[slot]);
            (f.vkCmdBindDescriptorSets)(
                cb,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.pipeline_layout,
                0,
                1,
                &sets[set_index],
                0,
                ptr::null(),
            );
            (f.vkCmdDraw)(cb, 4, cmd.count, 0, 0);
        }
        self.backdrop = support;
        Ok(())
    }

    /// Single-layer compatibility path used by offscreen captures and backends
    /// without an E6 strip. Presents one full-surface layer.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_draws(
        &mut self,
        cb: VkCommandBuffer,
        target_image: VkImage,
        extent: VkExtent2D,
        framebuffer: VkFramebuffer,
        frame: usize,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        icons: &[sofuu_ui::SpriteInstance],
    ) -> Result<(), String> {
        self.begin_pass(cb, extent, framebuffer);
        self.record_layer(
            cb,
            target_image,
            framebuffer,
            frame,
            [0, 0],
            extent,
            uniforms,
            dl,
            icons,
            false,
        )?;
        (self.device_fns.vkCmdEndRenderPass)(cb);
        Ok(())
    }

    pub fn render(&mut self, uniforms: &FrameUniforms, dl: &DrawList) -> Result<(), String> {
        if let Some(diag) = crate::backend::validate_draw_list(dl) {
            return Err(format!("{}: {}", diag.code, diag.detail));
        }
        if !self.initialized {
            return Err("E_UI_VULKAN: renderer is not initialized".to_string());
        }
        if self.offscreen.is_some() {
            return Err("E_UI_VULKAN: offscreen renderer cannot present to a window".to_string());
        }
        let scale = uniforms.scale_factor.max(1.0);
        let width = (uniforms.viewport_size[0] * scale).round().max(1.0) as u32;
        let height = (uniforms.viewport_size[1] * scale).round().max(1.0) as u32;
        // Minimized: the surface reports 0×0. Skip acquire/present entirely and wait for the
        // restore resize; rebuilding here would create an unusable swapchain and repeat every
        // frame because the reported extent can never match the requested size.
        if unsafe { self.surface_zero_extent() } {
            return Ok(());
        }
        let needs_rebuild = self.context_lost
            || self
                .swapchain
                .as_ref()
                .map(|s| s.extent.width != width || s.extent.height != height)
                .unwrap_or(true);
        if needs_rebuild {
            unsafe { self.rebuild_swapchain(width, height)? };
            self.context_lost = false;
        }

        unsafe {
            let f = self.device_fns;
            let dev = self.device;
            let frame = self.frame;

            // Provisional: any failure from here until a successful present must force a
            // swapchain rebuild, otherwise an acquired-but-never-presented image deadlocks
            // the next `vkAcquireNextImageKHR`.
            self.context_lost = true;

            // The previous submission that used these per-frame buffers must finish before the
            // CPU overwrites the persistently mapped memory.
            vk_check(
                (f.vkWaitForFences)(dev, 1, &self.fences[frame], 1, u64::MAX),
                "vkWaitForFences",
            )?;

            let icon_glyphs = dl.sprites.as_slice();
            if let Some(diag) = crate::backend::unsupported_sprite_diagnostic_for_pages(
                dl,
                self.image_page_count,
            ) {
                crate::backend::log_diagnostic(&diag);
            }
            self.upload_frame(dl, icon_glyphs, frame, uniforms.viewport_size, false)?;

            let sc_handle = self
                .swapchain
                .as_ref()
                .ok_or_else(|| "E_UI_VULKAN: swapchain missing".to_string())?
                .handle;
            let mut image_index = 0u32;
            let acquire = (f.vkAcquireNextImageKHR)(
                dev,
                sc_handle,
                u64::MAX,
                self.image_available[frame],
                VK_NULL_HANDLE,
                &mut image_index,
            );
            if acquire == VK_ERROR_OUT_OF_DATE_KHR {
                self.context_lost = true;
                return Ok(());
            }
            if acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR {
                return Err(format!(
                    "E_UI_VULKAN: vkAcquireNextImageKHR failed ({acquire})"
                ));
            }
            // SUBOPTIMAL still yields a usable image; the extent check at the top rebuilds the
            // swapchain when the window actually changes size. Do not rebuild every frame on
            // drivers (notably Android) that persistently report SUBOPTIMAL.
            vk_check(
                (f.vkResetCommandBuffer)(self.command_buffers[frame], 0),
                "vkResetCommandBuffer",
            )?;

            let begin = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: ptr::null(),
            };
            let cb = self.command_buffers[frame];
            vk_check((f.vkBeginCommandBuffer)(cb, &begin), "vkBeginCommandBuffer")?;
            let sc = self
                .swapchain
                .as_ref()
                .ok_or_else(|| "E_UI_VULKAN: swapchain missing".to_string())?;
            let target_image = sc.images[image_index as usize];
            let target_framebuffer = sc.framebuffers[image_index as usize];
            let target_extent = sc.extent;
            self.record_draws(
                cb,
                target_image,
                target_extent,
                target_framebuffer,
                frame,
                uniforms,
                dl,
                icon_glyphs,
            )?;
            // The shared render pass leaves the drawable in COLOR_ATTACHMENT_OPTIMAL
            // so a backdrop can resume it; presentation needs PRESENT_SRC.
            self.barrier_image(
                cb,
                target_image,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                0,
            );
            vk_check((f.vkEndCommandBuffer)(cb), "vkEndCommandBuffer")?;

            // Reset the fence only once the command buffer is complete, so a recording error
            // cannot leave a permanently unsignaled fence that deadlocks the next frame.
            vk_check(
                (f.vkResetFences)(dev, 1, &self.fences[frame]),
                "vkResetFences",
            )?;
            let wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 1,
                pWaitSemaphores: &self.image_available[frame],
                pWaitDstStageMask: &wait_stage,
                commandBufferCount: 1,
                pCommandBuffers: &cb,
                signalSemaphoreCount: 1,
                pSignalSemaphores: &self.present_semaphores[image_index as usize],
            };
            vk_check(
                (f.vkQueueSubmit)(self.queue, 1, &submit, self.fences[frame]),
                "vkQueueSubmit",
            )?;
            let present = VkPresentInfoKHR {
                sType: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                pNext: ptr::null(),
                waitSemaphoreCount: 1,
                pWaitSemaphores: &self.present_semaphores[image_index as usize],
                swapchainCount: 1,
                pSwapchains: &sc_handle,
                pImageIndices: &image_index,
                pResults: ptr::null_mut(),
            };
            let presented = (f.vkQueuePresentKHR)(self.queue, &present);
            if presented == VK_ERROR_OUT_OF_DATE_KHR {
                self.context_lost = true;
            } else if presented != VK_SUCCESS && presented != VK_SUBOPTIMAL_KHR {
                return Err(format!(
                    "E_UI_VULKAN: vkQueuePresentKHR failed ({presented})"
                ));
            } else {
                // A SUBOPTIMAL present has still succeeded; retrying the swapchain forever
                // would burn CPU/GPU on drivers that keep returning it.
                self.context_lost = false;
            }
            self.frame = (self.frame + 1) % FRAMES_IN_FLIGHT;
        }
        Ok(())
    }

    /// Paint the app viewport plus an optional E6 strip layer in one
    /// submission. Both layers share the swapchain image and render pass; each
    /// layer gets its own viewport/scissor and buffer row.
    pub fn render_layers(
        &mut self,
        surface: [f32; 2],
        layers: &[crate::backend::RenderLayer<'_>],
    ) -> Result<(), String> {
        for layer in layers {
            if let Some(diag) = crate::backend::validate_draw_list(layer.dl) {
                return Err(format!("{}: {}", diag.code, diag.detail));
            }
        }
        if !self.initialized {
            return Err("E_UI_VULKAN: renderer is not initialized".to_string());
        }
        if self.offscreen.is_some() {
            return Err("E_UI_VULKAN: offscreen renderer cannot present to a window".to_string());
        }
        let Some(app) = layers.first() else {
            return Ok(());
        };
        let scale = layers
            .iter()
            .map(|l| l.uniforms.scale_factor)
            .fold(1.0f32, f32::max)
            .max(1.0);
        let width = (surface[0] * scale).round().max(1.0) as u32;
        let height = (surface[1] * scale).round().max(1.0) as u32;
        if unsafe { self.surface_zero_extent() } {
            return Ok(());
        }
        let needs_rebuild = self.context_lost
            || self
                .swapchain
                .as_ref()
                .map(|s| s.extent.width != width || s.extent.height != height)
                .unwrap_or(true);
        if needs_rebuild {
            unsafe { self.rebuild_swapchain(width, height)? };
            self.context_lost = false;
        }

        unsafe {
            let f = self.device_fns;
            let dev = self.device;
            let frame = self.frame;
            self.context_lost = true;
            vk_check(
                (f.vkWaitForFences)(dev, 1, &self.fences[frame], 1, u64::MAX),
                "vkWaitForFences",
            )?;

            let app_icons = app.dl.sprites.as_slice();
            self.upload_frame(app.dl, app_icons, frame, app.uniforms.viewport_size, false)?;
            let strip = layers.get(1);
            let strip_icons = strip.map(|s| s.dl.sprites.as_slice());
            if let (Some(strip), Some(icons)) = (strip, strip_icons) {
                self.upload_frame(strip.dl, icons, frame, strip.uniforms.viewport_size, true)?;
            }

            let sc_handle = self
                .swapchain
                .as_ref()
                .ok_or_else(|| "E_UI_VULKAN: swapchain missing".to_string())?
                .handle;
            let mut image_index = 0u32;
            let acquire = (f.vkAcquireNextImageKHR)(
                dev,
                sc_handle,
                u64::MAX,
                self.image_available[frame],
                VK_NULL_HANDLE,
                &mut image_index,
            );
            if acquire == VK_ERROR_OUT_OF_DATE_KHR {
                self.context_lost = true;
                return Ok(());
            }
            if acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR {
                return Err(format!(
                    "E_UI_VULKAN: vkAcquireNextImageKHR failed ({acquire})"
                ));
            }
            vk_check(
                (f.vkResetCommandBuffer)(self.command_buffers[frame], 0),
                "vkResetCommandBuffer",
            )?;
            let begin = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: ptr::null(),
            };
            let cb = self.command_buffers[frame];
            vk_check((f.vkBeginCommandBuffer)(cb, &begin), "vkBeginCommandBuffer")?;
            let sc = self
                .swapchain
                .as_ref()
                .ok_or_else(|| "E_UI_VULKAN: swapchain missing".to_string())?;
            self.begin_pass(cb, sc.extent, sc.framebuffers[image_index as usize]);
            let target_image = sc.images[image_index as usize];
            let target_framebuffer = sc.framebuffers[image_index as usize];
            let app_extent = VkExtent2D {
                width: (app.uniforms.viewport_size[0] * scale).round().max(1.0) as u32,
                height: (app.uniforms.viewport_size[1] * scale).round().max(1.0) as u32,
            };
            self.record_layer(
                cb,
                target_image,
                target_framebuffer,
                frame,
                [0, 0],
                app_extent,
                &app.uniforms,
                app.dl,
                app_icons,
                false,
            )?;
            if let (Some(strip), Some(icons)) = (strip, strip_icons.as_ref()) {
                let strip_extent = VkExtent2D {
                    width: (strip.uniforms.viewport_size[0] * scale).round().max(1.0) as u32,
                    height: (strip.uniforms.viewport_size[1] * scale).round().max(1.0) as u32,
                };
                self.record_layer(
                    cb,
                    target_image,
                    target_framebuffer,
                    frame,
                    [
                        (strip.origin[0] * scale).round() as i32,
                        (strip.origin[1] * scale).round() as i32,
                    ],
                    strip_extent,
                    &strip.uniforms,
                    strip.dl,
                    icons,
                    true,
                )?;
            }
            (f.vkCmdEndRenderPass)(cb);
            self.barrier_image(
                cb,
                target_image,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                0,
            );
            vk_check((f.vkEndCommandBuffer)(cb), "vkEndCommandBuffer")?;

            vk_check(
                (f.vkResetFences)(dev, 1, &self.fences[frame]),
                "vkResetFences",
            )?;
            let wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 1,
                pWaitSemaphores: &self.image_available[frame],
                pWaitDstStageMask: &wait_stage,
                commandBufferCount: 1,
                pCommandBuffers: &cb,
                signalSemaphoreCount: 1,
                pSignalSemaphores: &self.present_semaphores[image_index as usize],
            };
            vk_check(
                (f.vkQueueSubmit)(self.queue, 1, &submit, self.fences[frame]),
                "vkQueueSubmit",
            )?;
            let present = VkPresentInfoKHR {
                sType: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                pNext: ptr::null(),
                waitSemaphoreCount: 1,
                pWaitSemaphores: &self.present_semaphores[image_index as usize],
                swapchainCount: 1,
                pSwapchains: &sc_handle,
                pImageIndices: &image_index,
                pResults: ptr::null_mut(),
            };
            let presented = (f.vkQueuePresentKHR)(self.queue, &present);
            if presented == VK_ERROR_OUT_OF_DATE_KHR {
                self.context_lost = true;
            } else if presented != VK_SUCCESS && presented != VK_SUBOPTIMAL_KHR {
                return Err(format!(
                    "E_UI_VULKAN: vkQueuePresentKHR failed ({presented})"
                ));
            } else {
                self.context_lost = false;
            }
            self.frame = (self.frame + 1) % FRAMES_IN_FLIGHT;
        }
        Ok(())
    }

    /// Render one frame into a surface-free target and return tightly packed top-down RGBA8.
    ///
    /// This is the R6 headless path. It is synchronous (submit + `vkQueueWaitIdle`) because
    /// callers capture one frame at a time; no swapchain, acquire or present is involved.
    pub fn render_offscreen(
        &mut self,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if let Some(diag) = crate::backend::validate_draw_list(dl) {
            return Err(format!("{}: {}", diag.code, diag.detail));
        }
        if !self.initialized {
            return Err("E_UI_VULKAN: renderer is not initialized".to_string());
        }
        if self.offscreen.is_none() {
            return Err("E_UI_VULKAN: renderer has no offscreen target".to_string());
        }
        let width = width.max(1);
        let height = height.max(1);
        unsafe {
            let f = self.device_fns;
            let dev = self.device;
            let resized = self
                .offscreen
                .as_ref()
                .map(|t| t.extent.width != width || t.extent.height != height)
                .unwrap_or(true);
            if resized {
                vk_check(
                    (f.vkDeviceWaitIdle)(dev),
                    "vkDeviceWaitIdle(offscreen resize)",
                )?;
                self.destroy_offscreen_target();
                self.create_offscreen_target(width, height)?;
                self.create_framebuffers()?;
            }
            vk_check(
                (f.vkDeviceWaitIdle)(dev),
                "vkDeviceWaitIdle(offscreen frame)",
            )?;

            let frame = self.frame;
            let icon_glyphs = dl.sprites.as_slice();
            if let Some(diag) = crate::backend::unsupported_sprite_diagnostic_for_pages(
                dl,
                self.image_page_count,
            ) {
                crate::backend::log_diagnostic(&diag);
            }
            self.upload_frame(dl, icon_glyphs, frame, uniforms.viewport_size, false)?;

            let cb = self.command_buffers[frame];
            vk_check(
                (f.vkResetCommandBuffer)(cb, 0),
                "vkResetCommandBuffer(offscreen)",
            )?;
            let begin = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: ptr::null(),
            };
            vk_check(
                (f.vkBeginCommandBuffer)(cb, &begin),
                "vkBeginCommandBuffer(offscreen)",
            )?;
            let target = self
                .offscreen
                .as_ref()
                .ok_or_else(|| "E_UI_VULKAN: offscreen target missing".to_string())?;
            let (image, framebuffer, extent, readback) = (
                target.image,
                target.framebuffer,
                target.extent,
                target.readback.handle,
            );
            self.record_draws(
                cb,
                image,
                extent,
                framebuffer,
                frame,
                uniforms,
                dl,
                &icon_glyphs,
            )?;

            // The shared pass leaves the target in COLOR_ATTACHMENT_OPTIMAL; the
            // readback copy needs TRANSFER_SRC_OPTIMAL.
            self.barrier_image(
                cb,
                image,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT,
            );
            let range = VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            };
            let to_transfer = VkImageMemoryBarrier {
                sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                pNext: ptr::null(),
                srcAccessMask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT,
                oldLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                newLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                srcQueueFamilyIndex: u32::MAX,
                dstQueueFamilyIndex: u32::MAX,
                image,
                subresourceRange: range,
            };
            (f.vkCmdPipelineBarrier)(
                cb,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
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
                    layerCount: 1,
                },
                imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                imageExtent: VkExtent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                },
            };
            (f.vkCmdCopyImageToBuffer)(
                cb,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                readback,
                1,
                &region,
            );
            vk_check((f.vkEndCommandBuffer)(cb), "vkEndCommandBuffer(offscreen)")?;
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
                "vkQueueSubmit(offscreen)",
            )?;
            vk_check(
                (f.vkQueueWaitIdle)(self.queue),
                "vkQueueWaitIdle(offscreen)",
            )?;

            let target = self
                .offscreen
                .as_ref()
                .ok_or_else(|| "E_UI_VULKAN: offscreen target missing".to_string())?;
            let bytes = width as usize * height as usize * 4;
            if target.readback.mapped.is_null() || target.readback.capacity < bytes {
                return Err("E_UI_VULKAN: offscreen readback buffer is too small".to_string());
            }
            let mut out = vec![0u8; bytes];
            ptr::copy_nonoverlapping(target.readback.mapped, out.as_mut_ptr(), bytes);
            self.frame = (self.frame + 1) % FRAMES_IN_FLIGHT;
            Ok(out)
        }
    }
}
