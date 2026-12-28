#![allow(non_snake_case)]
#![allow(non_camel_case_types)]

//! Direct Vulkan 1.1 renderer (opt-in via `SOFUU_UI_BACKEND=vulkan`).
//!
//! The loader is a ~400-line dynamic `vkGetInstanceProcAddr` shim: `libvulkan.so.1` /
//! `vulkan-1.dll` is opened at runtime, so a machine without an ICD simply falls back to the
//! GL/GLES backend. Instance arrays are std430 storage buffers indexed by `gl_InstanceIndex`;
//! clip rectangles are a second storage buffer; the glyph atlas is an `R8_UNORM` sampled image.
//! Four pipelines share the exact Metal/GLSL geometry, SDF and premultiplied-alpha math.
//!
//! Precompiled SPIR-V lives in `src/shaders/spirv/*.spv` (regenerate with
//! `src/shaders/generate_spirv.sh` from `sofuu_ui::shaders::GLSL_450_SRC`); no
//! shaderc/glslc dependency is needed at build or run time.

use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;

use sofuu_ui::{ClipRect, DrawList, FrameUniforms, GlyphAtlas};

use crate::backend::MAX_CACHED_BACKDROPS;

mod backdrop;
mod device;
mod frame;
mod pipelines;
mod swapchain;

// ── Handles ────────────────────────────────────────────────────────────────────────────────
// Dispatchable Vulkan handles are pointers; non-dispatchable handles are pointer-sized values.
// `usize` is ABI-compatible with both `uint64_t` (64-bit) and the pointer form (32-bit).
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkHandle = usize;

type VkSurfaceKHR = VkHandle;
type VkSwapchainKHR = VkHandle;
type VkImage = VkHandle;
type VkImageView = VkHandle;
type VkBuffer = VkHandle;
type VkDeviceMemory = VkHandle;
type VkPipeline = VkHandle;
type VkPipelineLayout = VkHandle;
type VkDescriptorSetLayout = VkHandle;
type VkDescriptorPool = VkHandle;
type VkDescriptorSet = VkHandle;
type VkRenderPass = VkHandle;
type VkFramebuffer = VkHandle;
type VkShaderModule = VkHandle;
type VkSampler = VkHandle;
type VkFence = VkHandle;
type VkSemaphore = VkHandle;
type VkCommandPool = VkHandle;

type VkResult = i32;
const VK_SUCCESS: VkResult = 0;
const VK_SUBOPTIMAL_KHR: VkResult = 1000001003;
const VK_ERROR_OUT_OF_DATE_KHR: VkResult = -1000001004;
const VK_WHOLE_SIZE: u64 = u64::MAX;
const VK_NULL_HANDLE: VkHandle = 0;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: u32 = 19;
const VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: u32 = 20;
const VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: u32 = 22;
const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: u32 = 23;
const VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: u32 = 24;
const VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: u32 = 26;
const VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO: u32 = 27;
const VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO: u32 = 28;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO: u32 = 37;
const VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO: u32 = 38;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO: u32 = 43;
const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;
const VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR: u32 = 1000001000;
const VK_STRUCTURE_TYPE_PRESENT_INFO_KHR: u32 = 1000001001;
const VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR: u32 = 1000004000;
const VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR: u32 = 1000006000;
const VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR: u32 = 1000009000;
const VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR: u32 = 1000008000;

const VK_QUEUE_GRAPHICS_BIT: u32 = 1;
const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
const VK_FORMAT_R8_UNORM: u32 = 9;
const VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: u32 = 0;
const VK_PRESENT_MODE_MAILBOX_KHR: u32 = 1;
const VK_PRESENT_MODE_FIFO_KHR: u32 = 2;
const VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR: u32 = 1;
const VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR: u32 = 0x2;
const VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR: u32 = 0x8;
const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 0x1;
const VK_IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 0x2;
const VK_IMAGE_USAGE_SAMPLED_BIT: u32 = 0x4;
const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x10;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x1;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x2;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_IMAGE_TILING_OPTIMAL: u32 = 0;
const VK_IMAGE_TYPE_2D: u32 = 1;
const VK_IMAGE_VIEW_TYPE_2D: u32 = 1;
const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;
const VK_SAMPLE_COUNT_1_BIT: u32 = 1;
const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: u32 = 2;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;
const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: u32 = 1000001002;
const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 1;
const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x800;
const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x1000;
const VK_ACCESS_SHADER_READ_BIT: u32 = 0x20;
const VK_ACCESS_COLOR_ATTACHMENT_READ_BIT: u32 = 0x80;
const VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT: u32 = 0x100;
const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x1000;
const VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT: u32 = 0x400;
const VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT: u32 = 0x80;
const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: u32 = 0x1;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: u32 = 0x2000;
const VK_SUBPASS_EXTERNAL: u32 = 0xFFFFFFFF;
const VK_ATTACHMENT_LOAD_OP_LOAD: u32 = 0;
const VK_ATTACHMENT_LOAD_OP_CLEAR: u32 = 1;
const VK_ATTACHMENT_LOAD_OP_DONT_CARE: u32 = 2;
const VK_ATTACHMENT_STORE_OP_STORE: u32 = 0;
const VK_ATTACHMENT_STORE_OP_DONT_CARE: u32 = 1;
const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;
const VK_SHADER_STAGE_VERTEX_BIT: u32 = 0x1;
const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: u32 = 4;
const VK_POLYGON_MODE_FILL: u32 = 0;
const VK_CULL_MODE_NONE: u32 = 0;
const VK_FRONT_FACE_COUNTER_CLOCKWISE: u32 = 0;
const VK_BLEND_FACTOR_ONE: u32 = 1;
const VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: u32 = 7;
const VK_BLEND_OP_ADD: u32 = 0;
const VK_COLOR_COMPONENT_RGBA_BIT: u32 = 0xF;
const VK_DYNAMIC_STATE_VIEWPORT: u32 = 0;
const VK_DYNAMIC_STATE_SCISSOR: u32 = 1;
const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;
const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;
const VK_COMPARE_OP_NEVER: u32 = 0;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 4;
const VK_FENCE_CREATE_SIGNALED_BIT: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 2;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 1;

const FRAMES_IN_FLIGHT: usize = 2;

const VK_KHR_SURFACE_EXTENSION_NAME: &CStr = c"VK_KHR_surface";
const VK_KHR_SWAPCHAIN_EXTENSION_NAME: &CStr = c"VK_KHR_swapchain";
const VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME: &CStr = c"VK_KHR_wayland_surface";
const VK_KHR_XLIB_SURFACE_EXTENSION_NAME: &CStr = c"VK_KHR_xlib_surface";
const VK_KHR_WIN32_SURFACE_EXTENSION_NAME: &CStr = c"VK_KHR_win32_surface";
const VK_KHR_ANDROID_SURFACE_EXTENSION_NAME: &CStr = c"VK_KHR_android_surface";
#[cfg(target_os = "macos")]
const VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME: &CStr = c"VK_KHR_portability_enumeration";
#[cfg(target_os = "macos")]
const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: u32 = 0x1;
#[cfg(target_os = "macos")]
const VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME: &CStr = c"VK_KHR_portability_subset";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    Wayland,
    Xlib,
    Win32,
    Android,
}

#[derive(Clone, Copy)]
pub struct NativeSurface {
    pub kind: SurfaceKind,
    pub display: *mut c_void,
    pub window: *mut c_void,
}

// ── C ABI structs ──────────────────────────────────────────────────────────────────────────
#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtent2D {
    width: u32,
    height: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtent3D {
    width: u32,
    height: u32,
    depth: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkOffset2D {
    x: i32,
    y: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkOffset3D {
    x: i32,
    y: i32,
    z: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkRect2D {
    offset: VkOffset2D,
    extent: VkExtent2D,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkViewport {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    minDepth: f32,
    maxDepth: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkApplicationInfo {
    sType: u32,
    pNext: *const c_void,
    pApplicationName: *const c_char,
    applicationVersion: u32,
    pEngineName: *const c_char,
    engineVersion: u32,
    apiVersion: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkInstanceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    pApplicationInfo: *const VkApplicationInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extensionName: [c_char; 256],
    specVersion: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queueFlags: u32,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: VkExtent3D,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDeviceQueueCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    queueFamilyIndex: u32,
    queueCount: u32,
    pQueuePriorities: *const f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDeviceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    queueCreateInfoCount: u32,
    pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
    pEnabledFeatures: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSurfaceCapabilitiesKHR {
    minImageCount: u32,
    maxImageCount: u32,
    currentExtent: VkExtent2D,
    minImageExtent: VkExtent2D,
    maxImageExtent: VkExtent2D,
    maxImageArrayLayers: u32,
    supportedTransforms: u32,
    currentTransform: u32,
    supportedCompositeAlpha: u32,
    supportedUsageFlags: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSurfaceFormatKHR {
    format: u32,
    colorSpace: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSwapchainCreateInfoKHR {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    surface: VkSurfaceKHR,
    minImageCount: u32,
    imageFormat: u32,
    imageColorSpace: u32,
    imageExtent: VkExtent2D,
    imageArrayLayers: u32,
    imageUsage: u32,
    imageSharingMode: u32,
    queueFamilyIndexCount: u32,
    pQueueFamilyIndices: *const u32,
    preTransform: u32,
    compositeAlpha: u32,
    presentMode: u32,
    clipped: u32,
    oldSwapchain: VkSwapchainKHR,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkImageCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    imageType: u32,
    format: u32,
    extent: VkExtent3D,
    mipLevels: u32,
    arrayLayers: u32,
    samples: u32,
    tiling: u32,
    usage: u32,
    sharingMode: u32,
    queueFamilyIndexCount: u32,
    pQueueFamilyIndices: *const u32,
    initialLayout: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkImageViewCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    image: VkImage,
    viewType: u32,
    format: u32,
    components: [u32; 4],
    subresourceRange: VkImageSubresourceRange,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkImageSubresourceRange {
    aspectMask: u32,
    baseMipLevel: u32,
    levelCount: u32,
    baseArrayLayer: u32,
    layerCount: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkBufferCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharingMode: u32,
    queueFamilyIndexCount: u32,
    pQueueFamilyIndices: *const u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memoryTypeBits: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    allocationSize: u64,
    memoryTypeIndex: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceMemoryProperties {
    memoryTypeCount: u32,
    memoryTypes: [VkMemoryType; 32],
    memoryHeapCount: u32,
    memoryHeaps: [VkMemoryHeap; 16],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    propertyFlags: u32,
    heapIndex: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkBufferImageCopy {
    bufferOffset: u64,
    bufferRowLength: u32,
    bufferImageHeight: u32,
    imageSubresource: VkImageSubresourceLayers,
    imageOffset: VkOffset3D,
    imageExtent: VkExtent3D,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkImageSubresourceLayers {
    aspectMask: u32,
    mipLevel: u32,
    baseArrayLayer: u32,
    layerCount: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkImageCopy {
    srcSubresource: VkImageSubresourceLayers,
    srcOffset: VkOffset3D,
    dstSubresource: VkImageSubresourceLayers,
    dstOffset: VkOffset3D,
    extent: VkExtent3D,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkImageMemoryBarrier {
    sType: u32,
    pNext: *const c_void,
    srcAccessMask: u32,
    dstAccessMask: u32,
    oldLayout: u32,
    newLayout: u32,
    srcQueueFamilyIndex: u32,
    dstQueueFamilyIndex: u32,
    image: VkImage,
    subresourceRange: VkImageSubresourceRange,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkShaderModuleCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    codeSize: usize,
    pCode: *const u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineShaderStageCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    pName: *const c_char,
    pSpecializationInfo: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineVertexInputStateCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    vertexBindingDescriptionCount: u32,
    pVertexBindingDescriptions: *const c_void,
    vertexAttributeDescriptionCount: u32,
    pVertexAttributeDescriptions: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineInputAssemblyStateCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    topology: u32,
    primitiveRestartEnable: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineViewportStateCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    viewportCount: u32,
    pViewports: *const VkViewport,
    scissorCount: u32,
    pScissors: *const VkRect2D,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineRasterizationStateCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    depthClampEnable: u32,
    rasterizerDiscardEnable: u32,
    polygonMode: u32,
    cullMode: u32,
    frontFace: u32,
    depthBiasEnable: u32,
    depthBiasConstantFactor: f32,
    depthBiasClamp: f32,
    depthBiasSlopeFactor: f32,
    lineWidth: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineMultisampleStateCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    rasterizationSamples: u32,
    sampleShadingEnable: u32,
    minSampleShading: f32,
    pSampleMask: *const u32,
    alphaToCoverageEnable: u32,
    alphaToOneEnable: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineColorBlendAttachmentState {
    blendEnable: u32,
    srcColorBlendFactor: u32,
    dstColorBlendFactor: u32,
    colorBlendOp: u32,
    srcAlphaBlendFactor: u32,
    dstAlphaBlendFactor: u32,
    alphaBlendOp: u32,
    colorWriteMask: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineColorBlendStateCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    logicOpEnable: u32,
    logicOp: u32,
    attachmentCount: u32,
    pAttachments: *const VkPipelineColorBlendAttachmentState,
    blendConstants: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineDynamicStateCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    dynamicStateCount: u32,
    pDynamicStates: *const u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPushConstantRange {
    stageFlags: u32,
    offset: u32,
    size: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineLayoutCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    setLayoutCount: u32,
    pSetLayouts: *const VkDescriptorSetLayout,
    pushConstantRangeCount: u32,
    pPushConstantRanges: *const VkPushConstantRange,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkGraphicsPipelineCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    stageCount: u32,
    pStages: *const VkPipelineShaderStageCreateInfo,
    pVertexInputState: *const VkPipelineVertexInputStateCreateInfo,
    pInputAssemblyState: *const VkPipelineInputAssemblyStateCreateInfo,
    pTessellationState: *const c_void,
    pViewportState: *const VkPipelineViewportStateCreateInfo,
    pRasterizationState: *const VkPipelineRasterizationStateCreateInfo,
    pMultisampleState: *const VkPipelineMultisampleStateCreateInfo,
    pDepthStencilState: *const c_void,
    pColorBlendState: *const VkPipelineColorBlendStateCreateInfo,
    pDynamicState: *const VkPipelineDynamicStateCreateInfo,
    layout: VkPipelineLayout,
    renderPass: VkRenderPass,
    subpass: u32,
    basePipelineHandle: VkPipeline,
    basePipelineIndex: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkAttachmentDescription {
    flags: u32,
    format: u32,
    samples: u32,
    loadOp: u32,
    storeOp: u32,
    stencilLoadOp: u32,
    stencilStoreOp: u32,
    initialLayout: u32,
    finalLayout: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkAttachmentReference {
    attachment: u32,
    layout: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSubpassDescription {
    flags: u32,
    pipelineBindPoint: u32,
    inputAttachmentCount: u32,
    pInputAttachments: *const VkAttachmentReference,
    colorAttachmentCount: u32,
    pColorAttachments: *const VkAttachmentReference,
    pResolveAttachments: *const VkAttachmentReference,
    pDepthStencilAttachment: *const VkAttachmentReference,
    preserveAttachmentCount: u32,
    pPreserveAttachments: *const u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSubpassDependency {
    srcSubpass: u32,
    dstSubpass: u32,
    srcStageMask: u32,
    dstStageMask: u32,
    srcAccessMask: u32,
    dstAccessMask: u32,
    dependencyFlags: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkRenderPassCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    attachmentCount: u32,
    pAttachments: *const VkAttachmentDescription,
    subpassCount: u32,
    pSubpasses: *const VkSubpassDescription,
    dependencyCount: u32,
    pDependencies: *const VkSubpassDependency,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkFramebufferCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    renderPass: VkRenderPass,
    attachmentCount: u32,
    pAttachments: *const VkImageView,
    width: u32,
    height: u32,
    layers: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSamplerCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    magFilter: u32,
    minFilter: u32,
    mipmapMode: u32,
    addressModeU: u32,
    addressModeV: u32,
    addressModeW: u32,
    mipLodBias: f32,
    anisotropyEnable: u32,
    maxAnisotropy: f32,
    compareEnable: u32,
    compareOp: u32,
    minLod: f32,
    maxLod: f32,
    borderColor: u32,
    unnormalizedCoordinates: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptorType: u32,
    descriptorCount: u32,
    stageFlags: u32,
    pImmutableSamplers: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    bindingCount: u32,
    pBindings: *const VkDescriptorSetLayoutBinding,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptorCount: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorPoolCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    maxSets: u32,
    poolSizeCount: u32,
    pPoolSizes: *const VkDescriptorPoolSize,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    descriptorPool: VkDescriptorPool,
    descriptorSetCount: u32,
    pSetLayouts: *const VkDescriptorSetLayout,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: u64,
    range: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorImageInfo {
    sampler: VkSampler,
    imageView: VkImageView,
    imageLayout: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkWriteDescriptorSet {
    sType: u32,
    pNext: *const c_void,
    dstSet: VkDescriptorSet,
    dstBinding: u32,
    dstArrayElement: u32,
    descriptorCount: u32,
    descriptorType: u32,
    pImageInfo: *const VkDescriptorImageInfo,
    pBufferInfo: *const VkDescriptorBufferInfo,
    pTexelBufferView: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkCommandPoolCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    queueFamilyIndex: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkCommandBufferAllocateInfo {
    sType: u32,
    pNext: *const c_void,
    commandPool: VkCommandPool,
    level: u32,
    commandBufferCount: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkCommandBufferBeginInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    pInheritanceInfo: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkClearValue {
    color: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkRenderPassBeginInfo {
    sType: u32,
    pNext: *const c_void,
    renderPass: VkRenderPass,
    framebuffer: VkFramebuffer,
    renderArea: VkRect2D,
    clearValueCount: u32,
    pClearValues: *const VkClearValue,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkFenceCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSemaphoreCreateInfo {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkSubmitInfo {
    sType: u32,
    pNext: *const c_void,
    waitSemaphoreCount: u32,
    pWaitSemaphores: *const VkSemaphore,
    pWaitDstStageMask: *const u32,
    commandBufferCount: u32,
    pCommandBuffers: *const VkCommandBuffer,
    signalSemaphoreCount: u32,
    pSignalSemaphores: *const VkSemaphore,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPresentInfoKHR {
    sType: u32,
    pNext: *const c_void,
    waitSemaphoreCount: u32,
    pWaitSemaphores: *const VkSemaphore,
    swapchainCount: u32,
    pSwapchains: *const VkSwapchainKHR,
    pImageIndices: *const u32,
    pResults: *mut VkResult,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkWaylandSurfaceCreateInfoKHR {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    display: *mut c_void,
    surface: *mut c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkXlibSurfaceCreateInfoKHR {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    dpy: *mut c_void,
    window: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkWin32SurfaceCreateInfoKHR {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    hinstance: *mut c_void,
    hwnd: *mut c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkAndroidSurfaceCreateInfoKHR {
    sType: u32,
    pNext: *const c_void,
    flags: u32,
    window: *mut c_void,
}

type PFN_vkGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const c_char) -> *const c_void;
type PFN_vkGetDeviceProcAddr = unsafe extern "system" fn(VkDevice, *const c_char) -> *const c_void;
type PFN_vkCreateWaylandSurfaceKHR = unsafe extern "system" fn(
    VkInstance,
    *const VkWaylandSurfaceCreateInfoKHR,
    *const c_void,
    *mut VkSurfaceKHR,
) -> VkResult;
type PFN_vkCreateXlibSurfaceKHR = unsafe extern "system" fn(
    VkInstance,
    *const VkXlibSurfaceCreateInfoKHR,
    *const c_void,
    *mut VkSurfaceKHR,
) -> VkResult;
type PFN_vkCreateWin32SurfaceKHR = unsafe extern "system" fn(
    VkInstance,
    *const VkWin32SurfaceCreateInfoKHR,
    *const c_void,
    *mut VkSurfaceKHR,
) -> VkResult;
type PFN_vkCreateAndroidSurfaceKHR = unsafe extern "system" fn(
    VkInstance,
    *const VkAndroidSurfaceCreateInfoKHR,
    *const c_void,
    *mut VkSurfaceKHR,
) -> VkResult;

macro_rules! vk_struct {
    ($name:ident { $( fn $fn:ident($($arg:ident: $ty:ty),*) -> $ret:ty; )* }) => {
        #[derive(Clone, Copy)]
        #[allow(dead_code)]
        struct $name {
            $( $fn: unsafe extern "system" fn($($ty),*) -> $ret, )*
        }

        impl $name {
            /// Resolve every entry point through `get`, failing with the precise missing name.
            unsafe fn load(get: &dyn Fn(&CStr) -> *const c_void) -> Result<Self, String> {
                $(
                    let $fn: unsafe extern "system" fn($($ty),*) -> $ret = {
                        let c = CString::new(stringify!($fn))
                            .map_err(|_| format!("E_UI_VULKAN_MISSING: invalid symbol `{}`", stringify!($fn)))?;
                        let p = get(&c);
                        if p.is_null() {
                            return Err(format!(
                                "E_UI_VULKAN_MISSING: required entry point `{}` is unavailable",
                                stringify!($fn)
                            ));
                        }
                        std::mem::transmute::<*const c_void, unsafe extern "system" fn($($ty),*) -> $ret>(p)
                    };
                )*
                Ok(Self { $($fn),* })
            }
        }
    };
}

vk_struct!(VkGlobalFns {
    fn vkCreateInstance(info: *const VkInstanceCreateInfo, allocator: *const c_void, out: *mut VkInstance) -> VkResult;
    fn vkEnumerateInstanceExtensionProperties(layer: *const c_char, count: *mut u32, props: *mut VkExtensionProperties) -> VkResult;
});

vk_struct!(VkInstanceFns {
    fn vkDestroyInstance(instance: VkInstance, allocator: *const c_void) -> ();
    fn vkGetDeviceProcAddr(device: VkDevice, name: *const c_char) -> *const c_void;
    fn vkEnumeratePhysicalDevices(instance: VkInstance, count: *mut u32, devices: *mut VkPhysicalDevice) -> VkResult;
    fn vkGetPhysicalDeviceQueueFamilyProperties(device: VkPhysicalDevice, count: *mut u32, props: *mut VkQueueFamilyProperties) -> ();
    fn vkGetPhysicalDeviceMemoryProperties(device: VkPhysicalDevice, props: *mut VkPhysicalDeviceMemoryProperties) -> ();
    fn vkGetPhysicalDeviceSurfaceSupportKHR(device: VkPhysicalDevice, family: u32, surface: VkSurfaceKHR, supported: *mut u32) -> VkResult;
    fn vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device: VkPhysicalDevice, surface: VkSurfaceKHR, caps: *mut VkSurfaceCapabilitiesKHR) -> VkResult;
    fn vkGetPhysicalDeviceSurfaceFormatsKHR(device: VkPhysicalDevice, surface: VkSurfaceKHR, count: *mut u32, formats: *mut VkSurfaceFormatKHR) -> VkResult;
    fn vkGetPhysicalDeviceSurfacePresentModesKHR(device: VkPhysicalDevice, surface: VkSurfaceKHR, count: *mut u32, modes: *mut u32) -> VkResult;
    fn vkCreateDevice(device: VkPhysicalDevice, info: *const VkDeviceCreateInfo, allocator: *const c_void, out: *mut VkDevice) -> VkResult;
    fn vkDestroySurfaceKHR(instance: VkInstance, surface: VkSurfaceKHR, allocator: *const c_void) -> ();
});

vk_struct!(VkDeviceFns {
    fn vkDestroyDevice(device: VkDevice, allocator: *const c_void) -> ();
    fn vkGetDeviceQueue(device: VkDevice, family: u32, index: u32, out: *mut VkQueue) -> ();
    fn vkDeviceWaitIdle(device: VkDevice) -> VkResult;
    fn vkCreateSwapchainKHR(device: VkDevice, info: *const VkSwapchainCreateInfoKHR, allocator: *const c_void, out: *mut VkSwapchainKHR) -> VkResult;
    fn vkDestroySwapchainKHR(device: VkDevice, swapchain: VkSwapchainKHR, allocator: *const c_void) -> ();
    fn vkGetSwapchainImagesKHR(device: VkDevice, swapchain: VkSwapchainKHR, count: *mut u32, images: *mut VkImage) -> VkResult;
    fn vkCreateImageView(device: VkDevice, info: *const VkImageViewCreateInfo, allocator: *const c_void, out: *mut VkImageView) -> VkResult;
    fn vkDestroyImageView(device: VkDevice, view: VkImageView, allocator: *const c_void) -> ();
    fn vkCreateRenderPass(device: VkDevice, info: *const VkRenderPassCreateInfo, allocator: *const c_void, out: *mut VkRenderPass) -> VkResult;
    fn vkDestroyRenderPass(device: VkDevice, pass: VkRenderPass, allocator: *const c_void) -> ();
    fn vkCreateFramebuffer(device: VkDevice, info: *const VkFramebufferCreateInfo, allocator: *const c_void, out: *mut VkFramebuffer) -> VkResult;
    fn vkDestroyFramebuffer(device: VkDevice, fb: VkFramebuffer, allocator: *const c_void) -> ();
    fn vkCreateShaderModule(device: VkDevice, info: *const VkShaderModuleCreateInfo, allocator: *const c_void, out: *mut VkShaderModule) -> VkResult;
    fn vkDestroyShaderModule(device: VkDevice, module: VkShaderModule, allocator: *const c_void) -> ();
    fn vkCreatePipelineLayout(device: VkDevice, info: *const VkPipelineLayoutCreateInfo, allocator: *const c_void, out: *mut VkPipelineLayout) -> VkResult;
    fn vkDestroyPipelineLayout(device: VkDevice, layout: VkPipelineLayout, allocator: *const c_void) -> ();
    fn vkCreateGraphicsPipelines(device: VkDevice, cache: VkHandle, count: u32, infos: *const VkGraphicsPipelineCreateInfo, allocator: *const c_void, out: *mut VkPipeline) -> VkResult;
    fn vkDestroyPipeline(device: VkDevice, pipeline: VkPipeline, allocator: *const c_void) -> ();
    fn vkCreateBuffer(device: VkDevice, info: *const VkBufferCreateInfo, allocator: *const c_void, out: *mut VkBuffer) -> VkResult;
    fn vkDestroyBuffer(device: VkDevice, buffer: VkBuffer, allocator: *const c_void) -> ();
    fn vkGetBufferMemoryRequirements(device: VkDevice, buffer: VkBuffer, out: *mut VkMemoryRequirements) -> ();
    fn vkAllocateMemory(device: VkDevice, info: *const VkMemoryAllocateInfo, allocator: *const c_void, out: *mut VkDeviceMemory) -> VkResult;
    fn vkFreeMemory(device: VkDevice, memory: VkDeviceMemory, allocator: *const c_void) -> ();
    fn vkBindBufferMemory(device: VkDevice, buffer: VkBuffer, memory: VkDeviceMemory, offset: u64) -> VkResult;
    fn vkMapMemory(device: VkDevice, memory: VkDeviceMemory, offset: u64, size: u64, flags: u32, out: *mut *mut c_void) -> VkResult;
    fn vkUnmapMemory(device: VkDevice, memory: VkDeviceMemory) -> ();
    fn vkCreateImage(device: VkDevice, info: *const VkImageCreateInfo, allocator: *const c_void, out: *mut VkImage) -> VkResult;
    fn vkDestroyImage(device: VkDevice, image: VkImage, allocator: *const c_void) -> ();
    fn vkGetImageMemoryRequirements(device: VkDevice, image: VkImage, out: *mut VkMemoryRequirements) -> ();
    fn vkBindImageMemory(device: VkDevice, image: VkImage, memory: VkDeviceMemory, offset: u64) -> VkResult;
    fn vkCreateSampler(device: VkDevice, info: *const VkSamplerCreateInfo, allocator: *const c_void, out: *mut VkSampler) -> VkResult;
    fn vkDestroySampler(device: VkDevice, sampler: VkSampler, allocator: *const c_void) -> ();
    fn vkCreateDescriptorSetLayout(device: VkDevice, info: *const VkDescriptorSetLayoutCreateInfo, allocator: *const c_void, out: *mut VkDescriptorSetLayout) -> VkResult;
    fn vkDestroyDescriptorSetLayout(device: VkDevice, layout: VkDescriptorSetLayout, allocator: *const c_void) -> ();
    fn vkCreateDescriptorPool(device: VkDevice, info: *const VkDescriptorPoolCreateInfo, allocator: *const c_void, out: *mut VkDescriptorPool) -> VkResult;
    fn vkDestroyDescriptorPool(device: VkDevice, pool: VkDescriptorPool, allocator: *const c_void) -> ();
    fn vkAllocateDescriptorSets(device: VkDevice, info: *const VkDescriptorSetAllocateInfo, out: *mut VkDescriptorSet) -> VkResult;
    fn vkUpdateDescriptorSets(device: VkDevice, count: u32, writes: *const VkWriteDescriptorSet, copyCount: u32, copies: *const c_void) -> ();
    fn vkCreateCommandPool(device: VkDevice, info: *const VkCommandPoolCreateInfo, allocator: *const c_void, out: *mut VkCommandPool) -> VkResult;
    fn vkDestroyCommandPool(device: VkDevice, pool: VkCommandPool, allocator: *const c_void) -> ();
    fn vkAllocateCommandBuffers(device: VkDevice, info: *const VkCommandBufferAllocateInfo, out: *mut VkCommandBuffer) -> VkResult;
    fn vkBeginCommandBuffer(cmd: VkCommandBuffer, info: *const VkCommandBufferBeginInfo) -> VkResult;
    fn vkEndCommandBuffer(cmd: VkCommandBuffer) -> VkResult;
    fn vkResetCommandBuffer(cmd: VkCommandBuffer, flags: u32) -> VkResult;
    fn vkCmdBeginRenderPass(cmd: VkCommandBuffer, info: *const VkRenderPassBeginInfo, contents: u32) -> ();
    fn vkCmdEndRenderPass(cmd: VkCommandBuffer) -> ();
    fn vkCmdBindPipeline(cmd: VkCommandBuffer, bindPoint: u32, pipeline: VkPipeline) -> ();
    fn vkCmdBindDescriptorSets(cmd: VkCommandBuffer, bindPoint: u32, layout: VkPipelineLayout, firstSet: u32, setCount: u32, sets: *const VkDescriptorSet, dynamicOffsetCount: u32, dynamicOffsets: *const u32) -> ();
    fn vkCmdPushConstants(cmd: VkCommandBuffer, layout: VkPipelineLayout, stageFlags: u32, offset: u32, size: u32, values: *const c_void) -> ();
    fn vkCmdSetViewport(cmd: VkCommandBuffer, first: u32, count: u32, viewports: *const VkViewport) -> ();
    fn vkCmdSetScissor(cmd: VkCommandBuffer, first: u32, count: u32, scissors: *const VkRect2D) -> ();
    fn vkCmdDraw(cmd: VkCommandBuffer, vertexCount: u32, instanceCount: u32, firstVertex: u32, firstInstance: u32) -> ();
    fn vkCmdCopyBufferToImage(cmd: VkCommandBuffer, buffer: VkBuffer, image: VkImage, layout: u32, count: u32, regions: *const VkBufferImageCopy) -> ();
    fn vkCmdCopyImage(cmd: VkCommandBuffer, src: VkImage, srcLayout: u32, dst: VkImage, dstLayout: u32, count: u32, regions: *const VkImageCopy) -> ();
    fn vkCmdCopyImageToBuffer(cmd: VkCommandBuffer, image: VkImage, layout: u32, buffer: VkBuffer, count: u32, regions: *const VkBufferImageCopy) -> ();
    fn vkCmdPipelineBarrier(cmd: VkCommandBuffer, srcStage: u32, dstStage: u32, flags: u32, memoryBarrierCount: u32, memoryBarriers: *const c_void, bufferBarrierCount: u32, bufferBarriers: *const c_void, imageBarrierCount: u32, imageBarriers: *const VkImageMemoryBarrier) -> ();
    fn vkQueueSubmit(queue: VkQueue, count: u32, submits: *const VkSubmitInfo, fence: VkFence) -> VkResult;
    fn vkQueueWaitIdle(queue: VkQueue) -> VkResult;
    fn vkCreateSemaphore(device: VkDevice, info: *const VkSemaphoreCreateInfo, allocator: *const c_void, out: *mut VkSemaphore) -> VkResult;
    fn vkDestroySemaphore(device: VkDevice, semaphore: VkSemaphore, allocator: *const c_void) -> ();
    fn vkCreateFence(device: VkDevice, info: *const VkFenceCreateInfo, allocator: *const c_void, out: *mut VkFence) -> VkResult;
    fn vkDestroyFence(device: VkDevice, fence: VkFence, allocator: *const c_void) -> ();
    fn vkWaitForFences(device: VkDevice, count: u32, fences: *const VkFence, waitAll: u32, timeout: u64) -> VkResult;
    fn vkResetFences(device: VkDevice, count: u32, fences: *const VkFence) -> VkResult;
    fn vkAcquireNextImageKHR(device: VkDevice, swapchain: VkSwapchainKHR, timeout: u64, semaphore: VkSemaphore, fence: VkFence, index: *mut u32) -> VkResult;
    fn vkQueuePresentKHR(queue: VkQueue, info: *const VkPresentInfoKHR) -> VkResult;
});

struct DynLib {
    handle: *mut c_void,
}

impl DynLib {
    unsafe fn open(names: &[&str]) -> Option<Self> {
        for name in names {
            let c = CString::new(*name).ok()?;
            #[cfg(unix)]
            let handle = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            #[cfg(windows)]
            let handle = LoadLibraryA(c.as_ptr());
            if !handle.is_null() {
                return Some(Self { handle });
            }
        }
        None
    }
    unsafe fn sym(&self, name: &str) -> *mut c_void {
        let Ok(c) = CString::new(name) else {
            return ptr::null_mut();
        };
        #[cfg(unix)]
        let p = libc::dlsym(self.handle, c.as_ptr());
        #[cfg(windows)]
        let p = GetProcAddress(self.handle, c.as_ptr());
        p
    }
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

// ── Small helpers ──────────────────────────────────────────────────────────────────────────
fn vk_check(result: VkResult, what: &str) -> Result<(), String> {
    if result == VK_SUCCESS {
        Ok(())
    } else {
        Err(format!("E_UI_VULKAN: {what} failed (VkResult {result})"))
    }
}

unsafe fn find_memory_type(
    props: &VkPhysicalDeviceMemoryProperties,
    bits: u32,
    required: u32,
) -> Option<u32> {
    for i in 0..props.memoryTypeCount {
        let ty = props.memoryTypes[i as usize];
        if bits & (1u32 << i) != 0 && ty.propertyFlags & required == required {
            return Some(i);
        }
    }
    None
}

fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

const SHADER_QUAD_VERT: &[u8] = include_bytes!("../../shaders/spirv/quad.vert.spv");
const SHADER_QUAD_FRAG: &[u8] = include_bytes!("../../shaders/spirv/quad.frag.spv");
const SHADER_RIBBON_VERT: &[u8] = include_bytes!("../../shaders/spirv/ribbon.vert.spv");
const SHADER_RIBBON_FRAG: &[u8] = include_bytes!("../../shaders/spirv/ribbon.frag.spv");
const SHADER_STROKE_VERT: &[u8] = include_bytes!("../../shaders/spirv/stroke.vert.spv");
const SHADER_STROKE_FRAG: &[u8] = include_bytes!("../../shaders/spirv/stroke.frag.spv");
const SHADER_GLYPH_VERT: &[u8] = include_bytes!("../../shaders/spirv/glyph.vert.spv");
const SHADER_GLYPH_FRAG: &[u8] = include_bytes!("../../shaders/spirv/glyph.frag.spv");
const SHADER_SPRITE_VERT: &[u8] = include_bytes!("../../shaders/spirv/sprite.vert.spv");
const SHADER_SPRITE_FRAG: &[u8] = include_bytes!("../../shaders/spirv/sprite.frag.spv");
const SHADER_EFFECT_VERT: &[u8] = include_bytes!("../../shaders/spirv/effect.vert.spv");
const SHADER_EFFECT_FRAG: &[u8] = include_bytes!("../../shaders/spirv/effect.frag.spv");
const SHADER_PARTICLE_VERT: &[u8] = include_bytes!("../../shaders/spirv/particle.vert.spv");
const SHADER_PARTICLE_FRAG: &[u8] = include_bytes!("../../shaders/spirv/particle.frag.spv");
const SHADER_BACKDROP_VERT: &[u8] = include_bytes!("../../shaders/spirv/backdrop.vert.spv");
const SHADER_BACKDROP_FRAG: &[u8] = include_bytes!("../../shaders/spirv/backdrop.frag.spv");
const SHADER_BLUR_VERT: &[u8] = include_bytes!("../../shaders/spirv/blur.vert.spv");
const SHADER_BLUR_FRAG: &[u8] = include_bytes!("../../shaders/spirv/blur.frag.spv");

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    viewport: [f32; 2],
    atlas: [f32; 2],
    scale: f32,
    time: f32,
    clip_count: u32,
    /// First instance for this draw. The shader indexes `instances[base + gl_InstanceIndex]`
    /// instead of relying on `firstInstance`/`shaderDrawParameters`.
    base_instance: u32,
}

/// 32-byte block used by the backdrop composite and the Kawase blur pass. The
/// fields not relevant to a pass are simply ignored by its shader.
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct PostPush {
    viewport: [f32; 2],
    texel: [f32; 2],
    scale: f32,
    blur_offset: f32,
    clip_count: u32,
    first_instance: u32,
}

/// One renderable scratch image (attachment + optional sampling source).
struct BlurImage {
    image: VkImage,
    memory: VkDeviceMemory,
    view: VkImageView,
    framebuffer: VkFramebuffer,
    extent: VkExtent2D,
    layout: u32,
}

/// A cache slot: full-res snapshot plus the half-res Kawase ping-pong pair.
struct BackdropSlot {
    snapshot: BlurImage,
    blur_a: BlurImage,
    blur_b: BlurImage,
    /// One descriptor row per frame-in-flight so a slot can be recorded while a
    /// previous frame is still executing. Sets are immutable after creation.
    blur_sets: [[VkDescriptorSet; 3]; FRAMES_IN_FLIGHT],
    /// Row 0 samples the app layer's backdrop buffer, row 1 the E6 strip's.
    composite_sets: [[VkDescriptorSet; 2]; FRAMES_IN_FLIGHT],
    key: Option<u64>,
    last_used: u64,
}

/// Lazily created backdrop/blur resources for one target extent + format.
struct BackdropSupport {
    extent: VkExtent2D,
    target_format: u32,
    slots: Vec<BackdropSlot>,
    blur_pass: VkRenderPass,
    resume_pass: VkRenderPass,
    descriptor_layout: VkDescriptorSetLayout,
    pipeline_layout: VkPipelineLayout,
    descriptor_pool: VkDescriptorPool,
    backdrop_pipeline: VkPipeline,
    blur_pipeline: VkPipeline,
    sampler: VkSampler,
    clock: u64,
}

/// Per-frame counters shared by `blur_cache_stats`.
#[derive(Default, Clone, Copy)]
struct BlurCacheStats {
    hits: u64,
    misses: u64,
}

#[derive(Clone, Copy)]
struct HostBuffer {
    handle: VkBuffer,
    memory: VkDeviceMemory,
    mapped: *mut u8,
    capacity: usize,
}

struct Atlas {
    image: VkImage,
    memory: VkDeviceMemory,
    view: VkImageView,
    sampler: VkSampler,
    width: u32,
    height: u32,
    layers: u32,
}

struct Swapchain {
    handle: VkSwapchainKHR,
    images: Vec<VkImage>,
    views: Vec<VkImageView>,
    framebuffers: Vec<VkFramebuffer>,
    extent: VkExtent2D,
    format: u32,
    /// The surface advertises `TRANSFER_SRC`, so the drawable can be copied
    /// into the backdrop snapshot.
    backdrop_capable: bool,
}

/// Surface-free render target used by the headless emulator path.
struct OffscreenTarget {
    image: VkImage,
    memory: VkDeviceMemory,
    view: VkImageView,
    framebuffer: VkFramebuffer,
    extent: VkExtent2D,
    format: u32,
    readback: HostBuffer,
}

#[derive(Clone, Copy)]
struct FrameResources {
    quads: HostBuffer,
    ribbons: HostBuffer,
    strokes: HostBuffer,
    glyphs: HostBuffer,
    icons: HostBuffer,
    effects: HostBuffer,
    particles: HostBuffer,
    backdrops: HostBuffer,
    clips: HostBuffer,
}

impl FrameResources {
    const fn empty() -> Self {
        Self {
            quads: HostBuffer::empty(),
            ribbons: HostBuffer::empty(),
            strokes: HostBuffer::empty(),
            glyphs: HostBuffer::empty(),
            icons: HostBuffer::empty(),
            effects: HostBuffer::empty(),
            particles: HostBuffer::empty(),
            backdrops: HostBuffer::empty(),
            clips: HostBuffer::empty(),
        }
    }
}

impl HostBuffer {
    const fn empty() -> Self {
        Self {
            handle: VK_NULL_HANDLE,
            memory: VK_NULL_HANDLE,
            mapped: ptr::null_mut(),
            capacity: 0,
        }
    }
}

fn create_host_buffer(
    f: &VkDeviceFns,
    dev: VkDevice,
    mem: &VkPhysicalDeviceMemoryProperties,
    usage: u32,
    capacity: usize,
) -> Result<HostBuffer, String> {
    unsafe {
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: capacity as u64,
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut handle: VkBuffer = VK_NULL_HANDLE;
        vk_check(
            (f.vkCreateBuffer)(dev, &info, ptr::null(), &mut handle),
            "vkCreateBuffer",
        )?;
        let mut req: VkMemoryRequirements = std::mem::zeroed();
        (f.vkGetBufferMemoryRequirements)(dev, handle, &mut req);
        let ty = find_memory_type(
            mem,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
        .ok_or_else(|| "E_UI_VULKAN: no host-visible coherent memory type".to_string())?;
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
            (f.vkBindBufferMemory)(dev, handle, memory, 0),
            "vkBindBufferMemory",
        )?;
        let mut mapped: *mut c_void = ptr::null_mut();
        vk_check(
            (f.vkMapMemory)(dev, memory, 0, VK_WHOLE_SIZE, 0, &mut mapped),
            "vkMapMemory",
        )?;
        Ok(HostBuffer {
            handle,
            memory,
            mapped: mapped.cast(),
            capacity,
        })
    }
}

fn destroy_host_buffer(f: &VkDeviceFns, dev: VkDevice, b: &mut HostBuffer) {
    unsafe {
        if !b.mapped.is_null() {
            (f.vkUnmapMemory)(dev, b.memory);
            b.mapped = ptr::null_mut();
        }
        if b.handle != VK_NULL_HANDLE {
            (f.vkDestroyBuffer)(dev, b.handle, ptr::null());
            b.handle = VK_NULL_HANDLE;
        }
        if b.memory != VK_NULL_HANDLE {
            (f.vkFreeMemory)(dev, b.memory, ptr::null());
            b.memory = VK_NULL_HANDLE;
        }
        b.capacity = 0;
    }
}

fn grow_host_buffer(
    f: &VkDeviceFns,
    dev: VkDevice,
    mem: &VkPhysicalDeviceMemoryProperties,
    b: &mut HostBuffer,
    needed: usize,
) -> Result<bool, String> {
    if needed <= b.capacity {
        return Ok(false);
    }
    let mut new_cap = b.capacity.max(4096);
    while new_cap < needed {
        new_cap = new_cap.saturating_mul(2);
    }
    destroy_host_buffer(f, dev, b);
    *b = create_host_buffer(f, dev, mem, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, new_cap)?;
    Ok(true)
}

fn upload_host_buffer(b: &HostBuffer, bytes: &[u8]) -> Result<(), String> {
    if bytes.len() > b.capacity {
        return Err("E_UI_VULKAN: host buffer upload exceeds capacity".to_string());
    }
    if !bytes.is_empty() {
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), b.mapped, bytes.len()) };
    }
    Ok(())
}

// ── Vulkan renderer ────────────────────────────────────────────────────────────────────────
/// Prefer MAILBOX for the lowest-latency presentation, but FIFO is the only
/// mode every Vulkan surface is guaranteed to support.
fn choose_present_mode(supported: &[u32]) -> u32 {
    if supported.contains(&VK_PRESENT_MODE_MAILBOX_KHR) {
        VK_PRESENT_MODE_MAILBOX_KHR
    } else {
        VK_PRESENT_MODE_FIFO_KHR
    }
}

pub struct VulkanRenderer {
    /// Kept alive for the lifetime of the renderer; dropping it unloads libvulkan.
    _lib: DynLib,
    _get_instance_proc: PFN_vkGetInstanceProcAddr,
    _global: VkGlobalFns,
    instance_fns: VkInstanceFns,
    instance: VkInstance,
    surface: VkSurfaceKHR,
    physical: VkPhysicalDevice,
    memory_props: VkPhysicalDeviceMemoryProperties,
    device_fns: VkDeviceFns,
    device: VkDevice,
    queue: VkQueue,
    queue_family: u32,

    swapchain: Option<Swapchain>,
    offscreen: Option<OffscreenTarget>,
    render_pass: VkRenderPass,
    descriptor_layout: VkDescriptorSetLayout,
    descriptor_pool: VkDescriptorPool,
    pipeline_layout: VkPipelineLayout,
    pipelines: [VkPipeline; 7],
    /// Six instance/atlas sets per frame plus one extra set for the icon atlas. The
    /// sprite kind reuses the glyph pipeline with a glyph instance buffer, exactly like
    /// the GL/GLES backend, so no extra SPIR-V shaders are required.
    descriptor_sets: [[VkDescriptorSet; 7]; FRAMES_IN_FLIGHT],
    /// Second descriptor row for the E6 GPU strip layer. The strip is painted in
    /// the same render pass as the app but from its own vertex/index buffers, so
    /// the app layer's command buffer never aliases strip data.
    strip_descriptor_sets: [[VkDescriptorSet; 7]; FRAMES_IN_FLIGHT],
    command_pool: VkCommandPool,
    command_buffers: [VkCommandBuffer; FRAMES_IN_FLIGHT],
    fences: [VkFence; FRAMES_IN_FLIGHT],
    image_available: [VkSemaphore; FRAMES_IN_FLIGHT],
    /// One render-finished semaphore per swapchain image. Reusing a per-frame semaphore would be
    /// invalid when the presentation engine has not consumed the previous signal yet.
    present_semaphores: Vec<VkSemaphore>,
    frames: [FrameResources; FRAMES_IN_FLIGHT],
    /// Strip layer buffers: same layout as `frames`, uploaded separately so a
    /// single submission can draw app and strip without CPU/GPU aliasing.
    strip_frames: [FrameResources; FRAMES_IN_FLIGHT],
    atlas: Option<Atlas>,
    icon_atlas: Option<Atlas>,
    emoji_atlas: Option<Atlas>,
    image_atlas: Option<Atlas>,
    image_page_count: u32,
    frame: usize,
    extent: VkExtent2D,
    context_lost: bool,
    initialized: bool,
    /// Lazily created backdrop/blur scratch, rebuilt when the target changes.
    backdrop: Option<BackdropSupport>,
    blur_stats: BlurCacheStats,
    /// Bumped whenever the glyph/emoji atlases change so cached blur targets
    /// keyed on text content are invalidated.
    atlas_revision: u64,
}


impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            if self.device.is_null() {
                return;
            }
            let _ = (self.device_fns.vkDeviceWaitIdle)(self.device);
            self.destroy_backdrop_support();
            self.destroy_swapchain();
            self.destroy_offscreen_target();
            if self.render_pass != VK_NULL_HANDLE {
                (self.device_fns.vkDestroyRenderPass)(self.device, self.render_pass, ptr::null());
            }
            for p in self.pipelines {
                if p != VK_NULL_HANDLE {
                    (self.device_fns.vkDestroyPipeline)(self.device, p, ptr::null());
                }
            }
            if self.pipeline_layout != VK_NULL_HANDLE {
                (self.device_fns.vkDestroyPipelineLayout)(
                    self.device,
                    self.pipeline_layout,
                    ptr::null(),
                );
            }
            for atlas in [
                self.atlas.take(),
                self.icon_atlas.take(),
                self.emoji_atlas.take(),
                self.image_atlas.take(),
            ]
            .into_iter()
            .flatten()
            {
                (self.device_fns.vkDestroySampler)(self.device, atlas.sampler, ptr::null());
                (self.device_fns.vkDestroyImageView)(self.device, atlas.view, ptr::null());
                (self.device_fns.vkDestroyImage)(self.device, atlas.image, ptr::null());
                (self.device_fns.vkFreeMemory)(self.device, atlas.memory, ptr::null());
            }
            let f = self.device_fns;
            let dev = self.device;
            for frame in &mut self.frames {
                destroy_host_buffer(&f, dev, &mut frame.quads);
                destroy_host_buffer(&f, dev, &mut frame.ribbons);
                destroy_host_buffer(&f, dev, &mut frame.strokes);
                destroy_host_buffer(&f, dev, &mut frame.glyphs);
                destroy_host_buffer(&f, dev, &mut frame.icons);
                destroy_host_buffer(&f, dev, &mut frame.effects);
                destroy_host_buffer(&f, dev, &mut frame.particles);
                destroy_host_buffer(&f, dev, &mut frame.backdrops);
                destroy_host_buffer(&f, dev, &mut frame.clips);
            }
            for frame in &mut self.strip_frames {
                destroy_host_buffer(&f, dev, &mut frame.quads);
                destroy_host_buffer(&f, dev, &mut frame.ribbons);
                destroy_host_buffer(&f, dev, &mut frame.strokes);
                destroy_host_buffer(&f, dev, &mut frame.glyphs);
                destroy_host_buffer(&f, dev, &mut frame.icons);
                destroy_host_buffer(&f, dev, &mut frame.effects);
                destroy_host_buffer(&f, dev, &mut frame.particles);
                destroy_host_buffer(&f, dev, &mut frame.backdrops);
                destroy_host_buffer(&f, dev, &mut frame.clips);
            }
            if self.descriptor_pool != VK_NULL_HANDLE {
                (self.device_fns.vkDestroyDescriptorPool)(
                    self.device,
                    self.descriptor_pool,
                    ptr::null(),
                );
            }
            if self.descriptor_layout != VK_NULL_HANDLE {
                (self.device_fns.vkDestroyDescriptorSetLayout)(
                    self.device,
                    self.descriptor_layout,
                    ptr::null(),
                );
            }
            for i in 0..FRAMES_IN_FLIGHT {
                if self.fences[i] != VK_NULL_HANDLE {
                    (self.device_fns.vkDestroyFence)(self.device, self.fences[i], ptr::null());
                }
                if self.image_available[i] != VK_NULL_HANDLE {
                    (self.device_fns.vkDestroySemaphore)(
                        self.device,
                        self.image_available[i],
                        ptr::null(),
                    );
                }
            }
            if self.command_pool != VK_NULL_HANDLE {
                (self.device_fns.vkDestroyCommandPool)(self.device, self.command_pool, ptr::null());
            }
            (self.device_fns.vkDestroyDevice)(self.device, ptr::null());
            if self.surface != VK_NULL_HANDLE {
                (self.instance_fns.vkDestroySurfaceKHR)(self.instance, self.surface, ptr::null());
            }
            (self.instance_fns.vkDestroyInstance)(self.instance, ptr::null());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHADERS: [(&str, &[u8], bool); 16] = [
        ("quad.vert.spv", SHADER_QUAD_VERT, true),
        ("quad.frag.spv", SHADER_QUAD_FRAG, false),
        ("ribbon.vert.spv", SHADER_RIBBON_VERT, true),
        ("ribbon.frag.spv", SHADER_RIBBON_FRAG, false),
        ("stroke.vert.spv", SHADER_STROKE_VERT, true),
        ("stroke.frag.spv", SHADER_STROKE_FRAG, false),
        ("glyph.vert.spv", SHADER_GLYPH_VERT, true),
        ("glyph.frag.spv", SHADER_GLYPH_FRAG, false),
        ("effect.vert.spv", SHADER_EFFECT_VERT, true),
        ("effect.frag.spv", SHADER_EFFECT_FRAG, false),
        ("particle.vert.spv", SHADER_PARTICLE_VERT, true),
        ("particle.frag.spv", SHADER_PARTICLE_FRAG, false),
        ("backdrop.vert.spv", SHADER_BACKDROP_VERT, true),
        ("backdrop.frag.spv", SHADER_BACKDROP_FRAG, false),
        ("blur.vert.spv", SHADER_BLUR_VERT, true),
        ("blur.frag.spv", SHADER_BLUR_FRAG, false),
    ];

    const SPV_MAGIC: u32 = 0x0723_0203;
    const SPV_OP_NAME: u16 = 5;
    const SPV_OP_MEMBER_NAME: u16 = 6;
    const SPV_OP_ENTRY_POINT: u16 = 15;
    const SPV_OP_DECORATE: u16 = 71;
    const SPV_EXECUTION_MODEL_VERTEX: u32 = 0;
    const SPV_EXECUTION_MODEL_FRAGMENT: u32 = 4;
    const SPV_DECORATION_BINDING: u32 = 33;
    const SPV_DECORATION_DESCRIPTOR_SET: u32 = 34;

    fn words(bytes: &[u8]) -> Vec<u32> {
        assert_eq!(bytes.len() % 4, 0, "SPIR-V must be 32-bit word aligned");
        bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    }

    fn spv_string(inst: &[u32], first_word: usize) -> String {
        let mut out = String::new();
        for word in &inst[first_word..] {
            for byte in word.to_le_bytes() {
                if byte == 0 {
                    return out;
                }
                out.push(byte as char);
            }
        }
        out
    }

    /// Iterate `(opcode, words)` pairs over every instruction in the module.
    fn instructions(module: &[u32]) -> Vec<(u16, &[u32])> {
        assert!(module.len() >= 5);
        let mut out = Vec::new();
        let mut pc = 5;
        while pc < module.len() {
            let header = module[pc] as usize;
            let opcode = (header & 0xFFFF) as u16;
            let word_count = header >> 16;
            assert!(word_count >= 1, "instruction at word {pc} has zero length");
            assert!(pc + word_count <= module.len(), "truncated instruction");
            out.push((opcode, &module[pc..pc + word_count]));
            pc += word_count;
        }
        assert_eq!(pc, module.len());
        out
    }

    #[test]
    fn vulkan_offscreen_context_smoke() {
        let atlas = GlyphAtlas::builtin();
        let renderer = unsafe { VulkanRenderer::new_offscreen(&atlas) };
        assert!(
            renderer.is_ok(),
            "vulkan offscreen context: {:?}",
            renderer.err()
        );
    }

    #[test]
    fn vulkan_offscreen_replaces_opaque_layers() {
        use sofuu_ui::draw::{rgba8, QuadInstance, DRAW_KIND_QUAD};

        let atlas = GlyphAtlas::builtin();
        let mut renderer =
            unsafe { VulkanRenderer::new_offscreen(&atlas) }.expect("vulkan offscreen context");
        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        let quad = |color: u32| QuadInstance {
            rect: [0.0, 0.0, 64.0, 64.0],
            color_top: color,
            color_bottom: color,
            ..Default::default()
        };
        dl.quads.push(quad(rgba8(255, 0, 0, 255)));
        dl.quads.push(quad(rgba8(255, 251, 240, 255)));
        dl.cmds.push(sofuu_ui::draw::DrawCmd {
            kind: DRAW_KIND_QUAD,
            start: 0,
            count: 2,
            _pad: 0,
        });
        let uniforms = FrameUniforms {
            viewport_size: [64.0, 64.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let px = renderer
            .render_offscreen(&uniforms, &dl, 64, 64)
            .expect("vulkan offscreen render");
        let i = (32 * 64 + 32) * 4;
        // The second opaque quad must replace the first. Additive blending
        // (dst factor SRC_ALPHA instead of ONE_MINUS_SRC_ALPHA) would saturate
        // this pixel to white.
        assert_eq!(&px[i..i + 4], &[255, 251, 240, 255]);
    }

    #[test]
    fn vulkan_offscreen_renders_rgba_and_icons() {
        use sofuu_ui::draw::{QuadInstance, SpriteInstance, SPRITE_FLAG_SDF};
        use sofuu_ui::icons::IconAtlas;

        let atlas = GlyphAtlas::builtin();
        let mut renderer =
            unsafe { VulkanRenderer::new_offscreen(&atlas) }.expect("vulkan offscreen context");
        let icons = IconAtlas::builtin();
        let uv = icons.uv("menu").expect("menu icon");
        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        dl.push_quad(QuadInstance {
            rect: [0.0, 0.0, 64.0, 64.0],
            color_top: 0xFF0000FF,
            color_bottom: 0xFF0000FF,
            ..Default::default()
        });
        dl.push_sprite(
            SpriteInstance::new([8.0, 8.0, 48.0, 48.0], uv)
                .with_tint(0xFFFFFFFF)
                .with_tex(sofuu_ui::images::ICON_TEX_ID)
                .with_flags(SPRITE_FLAG_SDF),
        );
        let uniforms = FrameUniforms {
            viewport_size: [64.0, 64.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let px = renderer
            .render_offscreen(&uniforms, &dl, 64, 64)
            .expect("vulkan offscreen render");
        assert_eq!(px.len(), 64 * 64 * 4);
        // Sample a quad corner outside the icon's 8..56 bounds.
        let i = (4 * 64 + 4) * 4;
        assert!(px[i] > 200, "red channel = {}", px[i]);
        assert!(px[i + 1] < 60, "green channel = {}", px[i + 1]);
        assert_eq!(px[i + 3], 255, "alpha");
        // The menu glyph is white; the background quad is pure red. A missing sprite pass
        // therefore leaves every pixel with green == 0.
        let icon_pixels = px.chunks_exact(4).filter(|p| p[1] > 100).count();
        assert!(
            icon_pixels > 40,
            "icon sprite did not reach the framebuffer ({icon_pixels} pixels)"
        );
    }

    #[test]
    fn vulkan_offscreen_backdrop_blurs_caches_and_stays_deterministic() {
        use sofuu_ui::draw::{rgba8, BackdropRegion, QuadInstance};

        let atlas = GlyphAtlas::builtin();
        let mut renderer =
            unsafe { VulkanRenderer::new_offscreen(&atlas) }.expect("vulkan offscreen context");
        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        dl.push_quad(QuadInstance {
            rect: [0.0, 0.0, 64.0, 64.0],
            color_top: rgba8(200, 40, 40, 255),
            color_bottom: rgba8(200, 40, 40, 255),
            ..Default::default()
        });
        dl.push_backdrop(BackdropRegion {
            rect: [16.0, 16.0, 32.0, 32.0],
            radii: [8.0; 4],
            tint: rgba8(255, 255, 255, 128),
            rim: rgba8(255, 255, 255, 0),
            params: [18.0, 1.0, 0.0, 1.0],
            clip_id: 0,
            _pad: 0,
        });
        let uniforms = FrameUniforms {
            viewport_size: [64.0, 64.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let first = renderer
            .render_offscreen(&uniforms, &dl, 64, 64)
            .expect("vulkan offscreen backdrop");
        assert_eq!(first.len(), 64 * 64 * 4);
        let center = (32 * 64 + 32) * 4;
        let outside = (4 * 64 + 4) * 4;
        assert!(
            first[center + 1] > first[outside + 1] + 40,
            "frosted tint did not brighten the pane: {:?} vs {:?}",
            &first[center..center + 4],
            &first[outside..outside + 4]
        );
        assert!(first[outside + 1] < 80, "outside pixel must stay red");

        let second = renderer
            .render_offscreen(&uniforms, &dl, 64, 64)
            .expect("vulkan offscreen backdrop (cached)");
        assert_eq!(first, second, "backdrop compositing must be deterministic");
        assert_eq!(
            renderer.blur_cache_stats(),
            (1, 1),
            "second identical frame must reuse the cached blur target"
        );

        // A different blur radius keys a fresh slot.
        dl.backdrops[0].params[0] = 36.0;
        let _ = renderer
            .render_offscreen(&uniforms, &dl, 64, 64)
            .expect("vulkan offscreen backdrop (radius change)");
        assert_eq!(renderer.blur_cache_stats(), (1, 2));
    }

    #[test]
    fn present_mode_prefers_mailbox_and_falls_back_to_fifo() {
        assert_eq!(
            choose_present_mode(&[VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR]),
            VK_PRESENT_MODE_MAILBOX_KHR
        );
        assert_eq!(
            choose_present_mode(&[VK_PRESENT_MODE_FIFO_KHR]),
            VK_PRESENT_MODE_FIFO_KHR
        );
        assert_eq!(choose_present_mode(&[]), VK_PRESENT_MODE_FIFO_KHR);
    }

    #[test]
    fn all_committed_spirv_modules_have_valid_headers_and_stages() {
        for (name, bytes, is_vertex) in SHADERS {
            assert!(bytes.len() > 20, "{name} is too small");
            let module = words(bytes);
            assert_eq!(module[0], SPV_MAGIC, "{name} magic");
            // SPIR-V 1.0/1.1 encoding; glslang currently emits 1.0 for Vulkan 1.1 targets.
            let version = module[1];
            assert!(
                (0x0001_0000..=0x0001_0600).contains(&version),
                "{name} unexpected SPIR-V version {version:#010x}"
            );
            assert_eq!(module[4], 0, "{name} schema must be 0");
            assert!(module[3] > 0, "{name} id bound must be positive");

            let entry_models: Vec<u32> = instructions(&module)
                .into_iter()
                .filter(|(op, _)| *op == SPV_OP_ENTRY_POINT)
                .map(|(_, inst)| inst[1])
                .collect();
            assert_eq!(entry_models.len(), 1, "{name} must have one entry point");
            let expected = if is_vertex {
                SPV_EXECUTION_MODEL_VERTEX
            } else {
                SPV_EXECUTION_MODEL_FRAGMENT
            };
            assert_eq!(entry_models[0], expected, "{name} stage mismatch");
        }
    }

    #[test]
    fn every_module_declares_the_base_instance_push_member() {
        for (name, bytes, _) in SHADERS {
            if name.starts_with("backdrop.") || name.starts_with("blur.") {
                // Post pipelines use the `PostPush` block (`first_instance`).
                continue;
            }
            let module = words(bytes);
            let module_names: Vec<String> = instructions(&module)
                .into_iter()
                .filter(|(op, _)| *op == SPV_OP_NAME)
                .map(|(_, inst)| spv_string(inst, 2))
                .collect();
            assert!(
                module_names.iter().any(|n| n.ends_with("Instance")),
                "{name} does not declare its instance struct"
            );
            let members: Vec<String> = instructions(&module)
                .into_iter()
                .filter(|(op, _)| *op == SPV_OP_MEMBER_NAME)
                .map(|(_, inst)| spv_string(inst, 3))
                .collect();
            assert!(
                members.iter().any(|m| m == "base_instance"),
                "{name} is missing the base_instance push-constant member; \
                 first-instance draws would silently index the wrong instances"
            );
        }
    }

    #[test]
    fn shader_descriptor_bindings_match_the_rust_descriptor_layout() {
        for (name, bytes, _is_vertex) in SHADERS {
            let module = words(bytes);
            let mut sets = Vec::new();
            let mut bindings = Vec::new();
            for (op, inst) in instructions(&module) {
                if op != SPV_OP_DECORATE || inst.len() < 4 {
                    continue;
                }
                match inst[2] {
                    SPV_DECORATION_DESCRIPTOR_SET => sets.push(inst[3]),
                    SPV_DECORATION_BINDING => bindings.push(inst[3]),
                    _ => {}
                }
            }
            assert!(sets.iter().all(|s| *s == 0), "{name} uses a non-zero set");
            assert!(
                bindings.contains(&0),
                "{name} missing instance SSBO (binding 0)"
            );
            assert!(
                bindings.contains(&1),
                "{name} missing clip SSBO (binding 1)"
            );
            if name == "glyph.frag.spv" {
                assert!(
                    bindings.contains(&2),
                    "{name} missing glyph sampler (binding 2)"
                );
            }
        }
    }

    #[test]
    fn push_constant_layout_is_std430_compatible_32_bytes() {
        assert_eq!(std::mem::size_of::<PushConstants>(), 32);
        assert_eq!(std::mem::align_of::<PushConstants>(), 4);
        assert_eq!(std::mem::offset_of!(PushConstants, viewport), 0);
        assert_eq!(std::mem::offset_of!(PushConstants, atlas), 8);
        assert_eq!(std::mem::offset_of!(PushConstants, scale), 16);
        assert_eq!(std::mem::offset_of!(PushConstants, time), 20);
        assert_eq!(std::mem::offset_of!(PushConstants, clip_count), 24);
        assert_eq!(std::mem::offset_of!(PushConstants, base_instance), 28);
        // The backdrop/blur pipelines share the same push-constant size.
        assert_eq!(std::mem::size_of::<PostPush>(), 32);
        assert_eq!(std::mem::offset_of!(PostPush, viewport), 0);
        assert_eq!(std::mem::offset_of!(PostPush, texel), 8);
        assert_eq!(std::mem::offset_of!(PostPush, scale), 16);
        assert_eq!(std::mem::offset_of!(PostPush, blur_offset), 20);
        assert_eq!(std::mem::offset_of!(PostPush, clip_count), 24);
        assert_eq!(std::mem::offset_of!(PostPush, first_instance), 28);
    }

    #[test]
    fn backdrop_blur_modules_declare_the_post_bindings() {
        for (name, bytes) in [
            ("backdrop.vert.spv", SHADER_BACKDROP_VERT),
            ("backdrop.frag.spv", SHADER_BACKDROP_FRAG),
            ("blur.vert.spv", SHADER_BLUR_VERT),
            ("blur.frag.spv", SHADER_BLUR_FRAG),
        ] {
            let module = words(bytes);
            let mut sets = Vec::new();
            let mut bindings = Vec::new();
            for (op, inst) in instructions(&module) {
                if op != SPV_OP_DECORATE || inst.len() < 4 {
                    continue;
                }
                match inst[2] {
                    SPV_DECORATION_DESCRIPTOR_SET => sets.push(inst[3]),
                    SPV_DECORATION_BINDING => bindings.push(inst[3]),
                    _ => {}
                }
            }
            assert!(sets.iter().all(|s| *s == 0), "{name} uses a non-zero set");
            assert!(bindings.contains(&0), "{name} missing instance SSBO");
            assert!(bindings.contains(&1), "{name} missing clip SSBO");
            assert!(bindings.contains(&2), "{name} missing blur sampler");
        }
    }

    #[test]
    fn instance_and_clip_strides_match_the_shader_structs() {
        // std430: vec4 aligns to 16 B, uint/float to 4 B. These are the exact bytes copied
        // into the SSBOs and consumed as `QuadInstance[]` / `vec4 clips[]`.
        assert_eq!(std::mem::size_of::<sofuu_ui::QuadInstance>(), 80);
        assert_eq!(std::mem::size_of::<sofuu_ui::RibbonInstance>(), 48);
        assert_eq!(std::mem::size_of::<sofuu_ui::StrokeInstance>(), 48);
        assert_eq!(std::mem::size_of::<sofuu_ui::GlyphInstance>(), 48);
        assert_eq!(std::mem::size_of::<sofuu_ui::EffectQuadInstance>(), 80);
        assert_eq!(std::mem::size_of::<sofuu_ui::ParticleInstance>(), 32);
        assert_eq!(std::mem::size_of::<sofuu_ui::BackdropRegion>(), 64);
        assert_eq!(std::mem::size_of::<ClipRect>(), 16);
    }

    #[test]
    fn backdrop_spirv_declares_the_64_byte_std430_stride() {
        // `BackdropInstance` mixes a `uvec2` and a `vec4`: std430 aligns the
        // `vec4` to 16 B, so declaring `params` after `tint_rim` pads it to
        // offset 48 and grows the array stride to 80 B while the CPU uploads
        // 64 B. The committed module must keep the tight layout that mirrors
        // `sofuu_ui::BackdropRegion`.
        const SPV_DECORATION_ARRAY_STRIDE: u32 = 6;
        let module = words(SHADER_BACKDROP_VERT);
        let strides: Vec<u32> = instructions(&module)
            .into_iter()
            .filter(|(opcode, inst)| {
                *opcode == SPV_OP_DECORATE
                    && inst.len() >= 4
                    && inst[2] == SPV_DECORATION_ARRAY_STRIDE
            })
            .map(|(_, inst)| inst[3])
            .collect();
        assert!(
            strides.contains(&64),
            "backdrop.vert.spv must declare a 64-byte instance stride, got {strides:?}"
        );
        assert!(
            !strides.contains(&80),
            "backdrop.vert.spv fell back to the padded 80-byte layout"
        );
    }

    #[test]
    fn glsl_450_sources_declare_the_same_bindings() {
        let src = sofuu_ui::shaders::GLSL_450_SRC;
        assert!(src.contains("layout(std430, binding = 0) readonly buffer InstanceBlock"));
        assert!(src.contains("layout(std430, binding = 1) readonly buffer ClipsBlock"));
        assert!(src.contains("layout(binding = 2) uniform sampler2D atlas"));
        assert!(src.contains("layout(push_constant) uniform Push"));
        assert!(src.contains("uint base_instance;"));
        assert!(src.contains("instances[u.base_instance + gl_InstanceIndex]"));
    }
}
