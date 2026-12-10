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

use sofuu_ui::{ClipRect, DrawList, FrameUniforms, GlyphAtlas, GlyphInstance};

use crate::backend::MAX_CACHED_BACKDROPS;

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
                        let c = CString::new(stringify!($fn)).unwrap();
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
        let c = CString::new(name).ok().unwrap();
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

const SHADER_QUAD_VERT: &[u8] = include_bytes!("../shaders/spirv/quad.vert.spv");
const SHADER_QUAD_FRAG: &[u8] = include_bytes!("../shaders/spirv/quad.frag.spv");
const SHADER_RIBBON_VERT: &[u8] = include_bytes!("../shaders/spirv/ribbon.vert.spv");
const SHADER_RIBBON_FRAG: &[u8] = include_bytes!("../shaders/spirv/ribbon.frag.spv");
const SHADER_STROKE_VERT: &[u8] = include_bytes!("../shaders/spirv/stroke.vert.spv");
const SHADER_STROKE_FRAG: &[u8] = include_bytes!("../shaders/spirv/stroke.frag.spv");
const SHADER_GLYPH_VERT: &[u8] = include_bytes!("../shaders/spirv/glyph.vert.spv");
const SHADER_GLYPH_FRAG: &[u8] = include_bytes!("../shaders/spirv/glyph.frag.spv");
const SHADER_EFFECT_VERT: &[u8] = include_bytes!("../shaders/spirv/effect.vert.spv");
const SHADER_EFFECT_FRAG: &[u8] = include_bytes!("../shaders/spirv/effect.frag.spv");
const SHADER_PARTICLE_VERT: &[u8] = include_bytes!("../shaders/spirv/particle.vert.spv");
const SHADER_PARTICLE_FRAG: &[u8] = include_bytes!("../shaders/spirv/particle.frag.spv");
const SHADER_BACKDROP_VERT: &[u8] = include_bytes!("../shaders/spirv/backdrop.vert.spv");
const SHADER_BACKDROP_FRAG: &[u8] = include_bytes!("../shaders/spirv/backdrop.frag.spv");
const SHADER_BLUR_VERT: &[u8] = include_bytes!("../shaders/spirv/blur.vert.spv");
const SHADER_BLUR_FRAG: &[u8] = include_bytes!("../shaders/spirv/blur.frag.spv");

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
    pipelines: [VkPipeline; 6],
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

    unsafe fn new_internal(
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

        let app_name = CString::new("Sofuu UI").unwrap();
        let engine_name = CString::new("sofuu-gpu").unwrap();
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
            pipelines: [VK_NULL_HANDLE; 6],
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

    unsafe fn verify_instance_extensions(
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

    unsafe fn pick_physical_device(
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
    unsafe fn pick_physical_device_offscreen(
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

    unsafe fn create_surface(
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

    unsafe fn initialize_objects(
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
        let icons = sofuu_ui::icons::IconAtlas::builtin();
        self.icon_atlas = Some(self.create_atlas(icons.width, icons.height, &icons.pixels)?);
        self.allocate_descriptor_sets()?;
        self.write_descriptors();
        Ok(())
    }

    unsafe fn create_descriptor_layout(&mut self) -> Result<(), String> {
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

    unsafe fn allocate_descriptor_sets(&mut self) -> Result<(), String> {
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

    unsafe fn write_descriptors(&mut self) {
        for frame in 0..FRAMES_IN_FLIGHT {
            self.write_frame_descriptors(frame);
        }
    }

    /// Rewrite one frame slot's descriptor sets.
    ///
    /// Each slot points exclusively at that slot's buffers, so this is safe to
    /// call for `frame` while another slot's command buffer is still in flight
    /// (they never share a descriptor set or buffer).
    unsafe fn write_frame_descriptors(&mut self, frame: usize) {
        let (atlas, icon_atlas, emoji_atlas) =
            match (&self.atlas, &self.icon_atlas, &self.emoji_atlas) {
                (Some(a), Some(i), Some(e)) => (a, i, e),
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
            for (set_index, set) in sets.iter().enumerate().take(7) {
                let set = *set;
                let instance_index = if set_index == 6 { 4 } else { set_index };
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
                    pImageInfo: &emoji_image_info,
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

    /// Create the `TRANSFER_SRC` color image and its readback buffer. The framebuffer is
    /// created later by [`Self::create_framebuffers`] once the render pass exists.
    unsafe fn create_offscreen_target(&mut self, width: u32, height: u32) -> Result<(), String> {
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

    unsafe fn destroy_offscreen_target(&mut self) {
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

    unsafe fn create_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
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
    unsafe fn reset_frame_sync(&mut self) -> Result<(), String> {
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

    unsafe fn destroy_swapchain(&mut self) {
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

    unsafe fn create_render_pass(&mut self) -> Result<(), String> {
        // The pass always leaves the target in COLOR_ATTACHMENT_OPTIMAL: a
        // backdrop marker may end and resume rendering mid-command-buffer, and
        // the final present/copy transition is issued explicitly afterwards.
        let format = if let Some(target) = &self.offscreen {
            target.format
        } else {
            self.swapchain.as_ref().unwrap().format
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

    unsafe fn create_framebuffers(&mut self) -> Result<(), String> {
        let f = self.device_fns;
        if self.offscreen.is_some() {
            let target = self.offscreen.as_ref().unwrap();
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
            self.offscreen.as_mut().unwrap().framebuffer = fb;
            return Ok(());
        }
        let sc = self.swapchain.as_mut().unwrap();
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

    unsafe fn create_pipelines(&mut self) -> Result<(), String> {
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

        let entry = CString::new("main").unwrap();
        for (slot, (vert, frag)) in [
            (0usize, (SHADER_QUAD_VERT, SHADER_QUAD_FRAG)),
            (1, (SHADER_RIBBON_VERT, SHADER_RIBBON_FRAG)),
            (2, (SHADER_STROKE_VERT, SHADER_STROKE_FRAG)),
            (3, (SHADER_GLYPH_VERT, SHADER_GLYPH_FRAG)),
            (4, (SHADER_EFFECT_VERT, SHADER_EFFECT_FRAG)),
            (5, (SHADER_PARTICLE_VERT, SHADER_PARTICLE_FRAG)),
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

    // ── Backdrop blur (REM2) ───────────────────────────────────────────────

    /// Cache hits vs. misses for static-background backdrop reuse.
    pub fn blur_cache_stats(&self) -> (u64, u64) {
        (self.blur_stats.hits, self.blur_stats.misses)
    }

    /// A single-attachment pass used for the half-res Kawase targets and for
    /// resuming the main target after a snapshot.
    unsafe fn post_render_pass(&self, format: u32, load: u32) -> Result<VkRenderPass, String> {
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

    unsafe fn create_blur_image(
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

    unsafe fn destroy_blur_image(&self, img: &mut BlurImage) {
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

    unsafe fn destroy_backdrop_support(&mut self) {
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
    unsafe fn ensure_backdrop_support(&mut self, format: u32) -> Result<(), String> {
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
        let entry = CString::new("main").unwrap();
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

    unsafe fn write_backdrop_frame_descriptors(&mut self, frame: usize) {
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
    unsafe fn barrier_image(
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
    unsafe fn record_blur_chain(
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
    unsafe fn record_backdrop(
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
        icons: &[GlyphInstance],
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

    unsafe fn create_shader_module(&self, bytes: &[u8]) -> Result<VkShaderModule, String> {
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

    unsafe fn create_atlas(&self, width: u32, height: u32, pixels: &[u8]) -> Result<Atlas, String> {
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
    unsafe fn create_atlas_ex(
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

    unsafe fn destroy_atlas(&self, atlas: &mut Atlas) {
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
    unsafe fn upload_atlas_pixels(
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
                let existing = self.atlas.as_ref().unwrap();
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
                let existing = self.emoji_atlas.as_ref().unwrap();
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

    pub fn context_lost(&self) -> bool {
        self.context_lost
    }

    /// Whether the window surface currently reports a zero-sized drawable.
    ///
    /// Minimized windows report `currentExtent == 0×0`; rendering would either
    /// fail to acquire or rebuild the swapchain every frame. `false` on
    /// offscreen renderers (no surface).
    unsafe fn surface_zero_extent(&self) -> bool {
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

    unsafe fn rebuild_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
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

    /// Grow and upload every per-frame instance buffer, including the 1:1 SDF icon
    /// glyph stream. Returns once the persistently mapped memory is ready for recording.
    ///
    /// `strip` selects the E6 strip buffer row, so app and strip draws can share
    /// one submission without aliasing each other's mapped memory.
    unsafe fn upload_frame(
        &mut self,
        dl: &DrawList,
        icon_glyphs: &[GlyphInstance],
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
            icon_glyphs.len() * 48,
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
    unsafe fn begin_pass(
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
    unsafe fn record_layer(
        &mut self,
        cb: VkCommandBuffer,
        target_image: VkImage,
        framebuffer: VkFramebuffer,
        frame: usize,
        origin: [i32; 2],
        extent: VkExtent2D,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        icons: &[GlyphInstance],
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
            // Sprites (kind 4) reuse the glyph pipeline and the icon atlas
            // descriptor set.
            let (slot, set_index, max_len) = match kind {
                0 => (0, 0, dl.quads.len()),
                1 => (1, 1, dl.ribbons.len()),
                2 => (2, 2, dl.strokes.len()),
                3 => (3, 3, dl.glyphs.len()),
                4 => (3, 6, icon_count),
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
    unsafe fn record_draws(
        &mut self,
        cb: VkCommandBuffer,
        target_image: VkImage,
        extent: VkExtent2D,
        framebuffer: VkFramebuffer,
        frame: usize,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        icons: &[GlyphInstance],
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

            let icon_glyphs = crate::backend::sdf_icon_instances(dl);
            self.upload_frame(dl, &icon_glyphs, frame, uniforms.viewport_size, false)?;

            let mut image_index = 0u32;
            let acquire = (f.vkAcquireNextImageKHR)(
                dev,
                self.swapchain.as_ref().unwrap().handle,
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
            let sc = self.swapchain.as_ref().unwrap();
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
                &icon_glyphs,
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
                pSwapchains: &self.swapchain.as_ref().unwrap().handle,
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
        layers: &[super::RenderLayer<'_>],
    ) -> Result<(), String> {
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

            let app_icons = crate::backend::sdf_icon_instances(app.dl);
            self.upload_frame(app.dl, &app_icons, frame, app.uniforms.viewport_size, false)?;
            let strip = layers.get(1);
            let strip_icons = strip.map(|s| crate::backend::sdf_icon_instances(s.dl));
            if let (Some(strip), Some(icons)) = (strip, strip_icons.as_ref()) {
                self.upload_frame(strip.dl, icons, frame, strip.uniforms.viewport_size, true)?;
            }

            let mut image_index = 0u32;
            let acquire = (f.vkAcquireNextImageKHR)(
                dev,
                self.swapchain.as_ref().unwrap().handle,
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
            let sc = self.swapchain.as_ref().unwrap();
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
                &app_icons,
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
                pSwapchains: &self.swapchain.as_ref().unwrap().handle,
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
            let icon_glyphs = crate::backend::sdf_icon_instances(dl);
            self.upload_frame(dl, &icon_glyphs, frame, uniforms.viewport_size, false)?;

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
            let target = self.offscreen.as_ref().unwrap();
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

            let target = self.offscreen.as_ref().unwrap();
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
