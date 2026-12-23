#include "application.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <imgui.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

struct Vertex {
	float px, py, pz;
	float nx, ny, nz;
	float u, v; 
};

const Vertex cube_vertices[] = {
	// задняя (z = -0.5), нормаль -Z
	{-0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 0.0f},
	{ 0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 0.0f},
	{ 0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 1.0f},
	{-0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 1.0f},
	// передняя (z = +0.5), нормаль +Z
	{-0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 0.0f},
	{ 0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 0.0f},
	{ 0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 1.0f},
	{-0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 1.0f},
	// низ (y = -0.5), нормаль -Y
	{-0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 1.0f},
	{ 0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 1.0f},
	{ 0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 0.0f},
	{-0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 0.0f},
	// верх (y = +0.5), нормаль +Y
	{-0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 0.0f},
	{ 0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 0.0f},
	{ 0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 1.0f},
	{-0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 1.0f},
	// лево (x = -0.5), нормаль -X
	{-0.5f, -0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 0.0f},
	{-0.5f,  0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 1.0f},
	{-0.5f,  0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 1.0f},
	{-0.5f, -0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 0.0f},
	// право (x = +0.5), нормаль +X
	{ 0.5f, -0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 0.0f},
	{ 0.5f,  0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 1.0f},
	{ 0.5f,  0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 1.0f},
	{ 0.5f, -0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 0.0f},
};

const uint32_t cube_indices[] = {
	0, 1, 2,  2, 3, 0,       // задняя
	4, 6, 5,  6, 4, 7,       // передняя
	8, 10, 9,  10, 8, 11,    // низ
	12, 13, 14,  14, 15, 12, // верх
	16, 17, 18,  18, 19, 16, // лево
	20, 23, 22,  22, 21, 20, // право
};

// динамическое UBO 
struct UniformBufferObject {
	float model[16];
	float view[16];
	float proj[16];
	float cameraPos[4];
	float lightDirection[4];
	float lightColor[4];   // rgb + intensity в w
	float ambientColor[4];
	float specular[4];     // rgb + shininess в w
};

constexpr uint32_t OBJECT_COUNT = 3; 

struct ObjectTransform {
	glm::vec3 position;
	glm::vec3 rotation_deg;
	glm::vec3 scale;
};

namespace application {

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;

VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = VK_NULL_HANDLE;
void* uniform_mapped = nullptr;
VkDeviceSize ubo_aligned_size = 0; // выравнивание слотов dynamic UBO

// текстура albedo (image + view + sampler)
VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_allocation = VK_NULL_HANDLE;
VkImageView texture_image_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

VkPipeline graphics_pipeline = VK_NULL_HANDLE;

// Камера
glm::vec3 camera_position = glm::vec3(3.5f, 2.5f, 4.0f);
glm::vec3 camera_rotation_deg = glm::vec3(-25.0f, -140.0f, 0.0f); // pitch, yaw, roll
float camera_fov_deg = 45.0f;
float camera_near = 0.1f;
float camera_far = 100.0f;

// Модели (несколько объектов делят один descriptor set)
ObjectTransform objects[OBJECT_COUNT] = {
	{ glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f), glm::vec3(1.0f) },
	{ glm::vec3(-1.8f, 0.0f, -0.5f), glm::vec3(0.0f, 35.0f, 0.0f), glm::vec3(0.7f) },
	{ glm::vec3(1.8f, 0.0f, -0.3f), glm::vec3(0.0f, -20.0f, 0.0f), glm::vec3(0.85f) },
};
bool auto_rotate = true;

// Направленный свет
glm::vec3 light_direction = glm::vec3(-0.5f, -1.0f, -0.3f);
glm::vec3 light_color = glm::vec3(1.0f, 1.0f, 1.0f);
float light_intensity = 1.0f;

// Ambient + материал (Блинн-Фонг); albedo — из текстуры
glm::vec3 ambient_color = glm::vec3(0.12f, 0.12f, 0.14f);
glm::vec3 material_specular = glm::vec3(0.35f, 0.35f, 0.35f);
float material_shininess = 32.0f;

std::vector<char> readFile(const char* path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file.is_open()) {
		return {};
	}

	const size_t size = static_cast<size_t>(file.tellg());
	std::vector<char> buffer(size);
	file.seekg(0);
	file.read(buffer.data(), size);
	file.close();
	return buffer;
}

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
	return (value + alignment - 1) & ~(alignment - 1);
}

bool createBuffer(
	VkDeviceSize size,
	VkBufferUsageFlags usage,
	VmaAllocationCreateFlags alloc_flags,
	VkBuffer& buffer,
	VmaAllocation& allocation,
	VmaAllocationInfo* out_info = nullptr
) {
	auto& context = graphics::internal::context;

	VkBufferCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	info.size = size;
	info.usage = usage;

	VmaAllocationCreateInfo alloc{};
	alloc.usage = VMA_MEMORY_USAGE_AUTO;
	alloc.flags = alloc_flags;

	return vmaCreateBuffer(context.allocator, &info, &alloc, &buffer, &allocation, out_info) == VK_SUCCESS;
}

// GPU-копирование staging 
bool copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
	auto& context = graphics::internal::context;

	VkCommandPoolCreateInfo pool_info{};
	pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	pool_info.queueFamilyIndex = context.graphics_queue_index;

	VkCommandPool pool = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
		return false;
	}

	VkCommandBufferAllocateInfo alloc_info{};
	alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	alloc_info.commandPool = pool;
	alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	alloc_info.commandBufferCount = 1;

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(context.device, &alloc_info, &cmd) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, pool, nullptr);
		return false;
	}

	VkCommandBufferBeginInfo begin{};
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cmd, &begin);

	VkBufferCopy region{};
	region.size = size;
	vkCmdCopyBuffer(cmd, src, dst, 1, &region);

	vkEndCommandBuffer(cmd);

	VkSubmitInfo submit{};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &cmd;
	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyCommandPool(context.device, pool, nullptr);
	return true;
}

// вершинные/индексные данные в VRAM через staging
bool uploadToDeviceLocal(
	const void* data,
	VkDeviceSize size,
	VkBufferUsageFlags usage,
	VkBuffer& buffer,
	VmaAllocation& allocation
) {
	auto& context = graphics::internal::context;

	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_alloc = VK_NULL_HANDLE;
	VmaAllocationInfo staging_info{};

	if (!createBuffer(
			size,
			VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			staging,
			staging_alloc,
			&staging_info)) {
		return false;
	}

	memcpy(staging_info.pMappedData, data, static_cast<size_t>(size));

	if (!createBuffer(
			size,
			usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			0,
			buffer,
			allocation)) {
		vmaDestroyBuffer(context.allocator, staging, staging_alloc);
		return false;
	}

	const bool ok = copyBuffer(staging, buffer, size);
	vmaDestroyBuffer(context.allocator, staging, staging_alloc);
	return ok;
}

bool transitionImageLayout(
	VkCommandBuffer cmd,
	VkImage image,
	VkImageLayout old_layout,
	VkImageLayout new_layout
) {
	VkImageMemoryBarrier barrier{};
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.oldLayout = old_layout;
	barrier.newLayout = new_layout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	barrier.subresourceRange.baseMipLevel = 0;
	barrier.subresourceRange.levelCount = 1;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount = 1;

	VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
	VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

	if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED &&
	    new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		barrier.srcAccessMask = 0;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
	} else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
	           new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		dst_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	} else {
		return false;
	}

	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
	return true;
}

// PNG/JPEG с диска → staging → VkImage в VRAM + sampler
bool createTextureFromFile(const char* path) {
	auto& context = graphics::internal::context;

	int width = 0;
	int height = 0;
	int channels = 0;
	// иначе текстура вверх ногами (v=0 у низа грани, stb отдаёт верх файла первым)
	stbi_set_flip_vertically_on_load(true);
	stbi_uc* pixels = stbi_load(path, &width, &height, &channels, STBI_rgb_alpha);
	if (!pixels) {
		std::cerr << "Failed to load texture: " << path << " (" << stbi_failure_reason() << ")\n";
		return false;
	}

	const VkDeviceSize image_size = static_cast<VkDeviceSize>(width) * height * 4;

	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_alloc = VK_NULL_HANDLE;
	VmaAllocationInfo staging_info{};
	if (!createBuffer(
			image_size,
			VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			staging,
			staging_alloc,
			&staging_info)) {
		stbi_image_free(pixels);
		return false;
	}

	memcpy(staging_info.pMappedData, pixels, static_cast<size_t>(image_size));
	stbi_image_free(pixels);

	VkImageCreateInfo image_info{};
	image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	image_info.imageType = VK_IMAGE_TYPE_2D;
	image_info.extent.width = static_cast<uint32_t>(width);
	image_info.extent.height = static_cast<uint32_t>(height);
	image_info.extent.depth = 1;
	image_info.mipLevels = 1;
	image_info.arrayLayers = 1;
	image_info.format = VK_FORMAT_R8G8B8A8_SRGB;
	image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
	image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	image_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	image_info.samples = VK_SAMPLE_COUNT_1_BIT;

	VmaAllocationCreateInfo image_alloc{};
	image_alloc.usage = VMA_MEMORY_USAGE_AUTO;
	if (vmaCreateImage(context.allocator, &image_info, &image_alloc,
	                   &texture_image, &texture_allocation, nullptr) != VK_SUCCESS) {
		vmaDestroyBuffer(context.allocator, staging, staging_alloc);
		return false;
	}

	VkCommandPoolCreateInfo pool_info{};
	pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	pool_info.queueFamilyIndex = context.graphics_queue_index;

	VkCommandPool pool = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
		vmaDestroyBuffer(context.allocator, staging, staging_alloc);
		return false;
	}

	VkCommandBufferAllocateInfo alloc_info{};
	alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	alloc_info.commandPool = pool;
	alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	alloc_info.commandBufferCount = 1;

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	vkAllocateCommandBuffers(context.device, &alloc_info, &cmd);

	VkCommandBufferBeginInfo begin{};
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cmd, &begin);

	transitionImageLayout(cmd, texture_image,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

	VkBufferImageCopy region{};
	region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	region.imageSubresource.mipLevel = 0;
	region.imageSubresource.baseArrayLayer = 0;
	region.imageSubresource.layerCount = 1;
	region.imageExtent = {
		static_cast<uint32_t>(width),
		static_cast<uint32_t>(height),
		1
	};
	vkCmdCopyBufferToImage(
		cmd, staging, texture_image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	transitionImageLayout(cmd, texture_image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

	vkEndCommandBuffer(cmd);

	VkSubmitInfo submit{};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &cmd;
	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyCommandPool(context.device, pool, nullptr);
	vmaDestroyBuffer(context.allocator, staging, staging_alloc);

	VkImageViewCreateInfo view_info{};
	view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	view_info.image = texture_image;
	view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
	view_info.format = VK_FORMAT_R8G8B8A8_SRGB;
	view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	view_info.subresourceRange.baseMipLevel = 0;
	view_info.subresourceRange.levelCount = 1;
	view_info.subresourceRange.baseArrayLayer = 0;
	view_info.subresourceRange.layerCount = 1;

	if (vkCreateImageView(context.device, &view_info, nullptr, &texture_image_view) != VK_SUCCESS) {
		return false;
	}

	VkSamplerCreateInfo sampler_info{};
	sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	sampler_info.magFilter = VK_FILTER_LINEAR;
	sampler_info.minFilter = VK_FILTER_LINEAR;
	sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	sampler_info.anisotropyEnable = VK_FALSE;
	sampler_info.maxAnisotropy = 1.0f;
	sampler_info.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
	sampler_info.unnormalizedCoordinates = VK_FALSE;
	sampler_info.compareEnable = VK_FALSE;
	sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;

	if (vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler) != VK_SUCCESS) {
		return false;
	}

	return true;
}

bool initialize() {
	auto& context = graphics::internal::context;

	// vertex/index в device-local памяти
	if (!uploadToDeviceLocal(
			cube_vertices, sizeof(cube_vertices),
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
			vertex_buffer, vertex_allocation)) {
		return false;
	}

	if (!uploadToDeviceLocal(
			cube_indices, sizeof(cube_indices),
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			index_buffer, index_allocation)) {
		return false;
	}

	if (!createTextureFromFile("textures/cat.png")) {
		return false;
	}

	// динамический UBO — массив слотов по числу объектов
	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(context.physical_device, &props);
	ubo_aligned_size = alignUp(sizeof(UniformBufferObject), props.limits.minUniformBufferOffsetAlignment);

	const VkDeviceSize ubo_total_size = ubo_aligned_size * OBJECT_COUNT;
	VmaAllocationInfo ub_alloc_info{};
	if (!createBuffer(
			ubo_total_size,
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			uniform_buffer,
			uniform_allocation,
			&ub_alloc_info)) {
		return false;
	}
	uniform_mapped = ub_alloc_info.pMappedData;

	// один set — dynamic UBO + combined image sampler
	VkDescriptorSetLayoutBinding bindings[2]{};
	bindings[0].binding = 0;
	bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	bindings[0].descriptorCount = 1;
	bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

	bindings[1].binding = 1;
	bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	bindings[1].descriptorCount = 1;
	bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

	VkDescriptorSetLayoutCreateInfo layout_info{};
	layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	layout_info.bindingCount = 2;
	layout_info.pBindings = bindings;

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		return false;
	}

	VkPipelineLayoutCreateInfo pipeline_layout_info{};
	pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	pipeline_layout_info.setLayoutCount = 1;
	pipeline_layout_info.pSetLayouts = &descriptor_set_layout;

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		return false;
	}

	VkDescriptorPoolSize pool_sizes[2]{};
	pool_sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	pool_sizes[0].descriptorCount = 1;
	pool_sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	pool_sizes[1].descriptorCount = 1;

	VkDescriptorPoolCreateInfo pool_info{};
	pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	pool_info.poolSizeCount = 2;
	pool_info.pPoolSizes = pool_sizes;
	pool_info.maxSets = 1;

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		return false;
	}

	VkDescriptorSetAllocateInfo alloc_info{};
	alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	alloc_info.descriptorPool = descriptor_pool;
	alloc_info.descriptorSetCount = 1;
	alloc_info.pSetLayouts = &descriptor_set_layout;

	if (vkAllocateDescriptorSets(context.device, &alloc_info, &descriptor_set) != VK_SUCCESS) {
		return false;
	}

	VkDescriptorBufferInfo buffer_info{};
	buffer_info.buffer = uniform_buffer;
	buffer_info.offset = 0;
	buffer_info.range = sizeof(UniformBufferObject);

	VkDescriptorImageInfo image_info{};
	image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	image_info.imageView = texture_image_view;
	image_info.sampler = texture_sampler;

	VkWriteDescriptorSet writes[2]{};
	writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[0].dstSet = descriptor_set;
	writes[0].dstBinding = 0;
	writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	writes[0].descriptorCount = 1;
	writes[0].pBufferInfo = &buffer_info;

	writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[1].dstSet = descriptor_set;
	writes[1].dstBinding = 1;
	writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	writes[1].descriptorCount = 1;
	writes[1].pImageInfo = &image_info;

	vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);

	const std::vector<char> vert_code = readFile("shaders/cube.vert.spv");
	const std::vector<char> frag_code = readFile("shaders/cube.frag.spv");
	if (vert_code.empty() || frag_code.empty()) {
		return false;
	}

	VkShaderModuleCreateInfo vert_module_info{};
	vert_module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	vert_module_info.codeSize = vert_code.size();
	vert_module_info.pCode = reinterpret_cast<const uint32_t*>(vert_code.data());

	VkShaderModule vert_module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &vert_module_info, nullptr, &vert_module) != VK_SUCCESS) {
		return false;
	}

	VkShaderModuleCreateInfo frag_module_info{};
	frag_module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	frag_module_info.codeSize = frag_code.size();
	frag_module_info.pCode = reinterpret_cast<const uint32_t*>(frag_code.data());

	VkShaderModule frag_module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &frag_module_info, nullptr, &frag_module) != VK_SUCCESS) {
		vkDestroyShaderModule(context.device, vert_module, nullptr);
		return false;
	}

	VkPipelineShaderStageCreateInfo vert_stage{};
	vert_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	vert_stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
	vert_stage.module = vert_module;
	vert_stage.pName = "main";

	VkPipelineShaderStageCreateInfo frag_stage{};
	frag_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	frag_stage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	frag_stage.module = frag_module;
	frag_stage.pName = "main";

	VkPipelineShaderStageCreateInfo shader_stages[] = { vert_stage, frag_stage };

	VkVertexInputBindingDescription binding{};
	binding.binding = 0;
	binding.stride = sizeof(Vertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attributes[3]{};
	attributes[0].binding = 0;
	attributes[0].location = 0;
	attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[0].offset = offsetof(Vertex, px);

	attributes[1].binding = 0;
	attributes[1].location = 1;
	attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[1].offset = offsetof(Vertex, nx);

	attributes[2].binding = 0;
	attributes[2].location = 2; // UV
	attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
	attributes[2].offset = offsetof(Vertex, u);

	VkPipelineVertexInputStateCreateInfo vertex_input{};
	vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertex_input.vertexBindingDescriptionCount = 1;
	vertex_input.pVertexBindingDescriptions = &binding;
	vertex_input.vertexAttributeDescriptionCount = 3;
	vertex_input.pVertexAttributeDescriptions = attributes;

	VkPipelineInputAssemblyStateCreateInfo input_assembly{};
	input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	VkPipelineViewportStateCreateInfo viewport_state{};
	viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewport_state.viewportCount = 1;
	viewport_state.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rasterizer{};
	rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizer.cullMode = VK_CULL_MODE_BACK_BIT;
	rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizer.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo multisample{};
	multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	VkPipelineDepthStencilStateCreateInfo depth_stencil{};
	depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depth_stencil.depthTestEnable = VK_TRUE;
	depth_stencil.depthWriteEnable = VK_TRUE;
	depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS;

	VkPipelineColorBlendAttachmentState color_blend_attachment{};
	color_blend_attachment.colorWriteMask =
		VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

	VkPipelineColorBlendStateCreateInfo color_blend{};
	color_blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	color_blend.attachmentCount = 1;
	color_blend.pAttachments = &color_blend_attachment;

	VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	VkPipelineDynamicStateCreateInfo dynamic_state{};
	dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamic_state.dynamicStateCount = 2;
	dynamic_state.pDynamicStates = dynamic_states;

	VkGraphicsPipelineCreateInfo pipeline_info{};
	pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pipeline_info.stageCount = 2;
	pipeline_info.pStages = shader_stages;
	pipeline_info.pVertexInputState = &vertex_input;
	pipeline_info.pInputAssemblyState = &input_assembly;
	pipeline_info.pViewportState = &viewport_state;
	pipeline_info.pRasterizationState = &rasterizer;
	pipeline_info.pMultisampleState = &multisample;
	pipeline_info.pDepthStencilState = &depth_stencil;
	pipeline_info.pColorBlendState = &color_blend;
	pipeline_info.pDynamicState = &dynamic_state;
	pipeline_info.layout = pipeline_layout;
	pipeline_info.renderPass = context.render_pass;
	pipeline_info.subpass = 0;

	const VkResult pipeline_result = vkCreateGraphicsPipelines(
		context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &graphics_pipeline);

	vkDestroyShaderModule(context.device, frag_module, nullptr);
	vkDestroyShaderModule(context.device, vert_module, nullptr);

	return pipeline_result == VK_SUCCESS;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	if (graphics_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
		graphics_pipeline = VK_NULL_HANDLE;
	}

	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		descriptor_pool = VK_NULL_HANDLE;
		descriptor_set = VK_NULL_HANDLE;
	}

	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}

	if (descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
		descriptor_set_layout = VK_NULL_HANDLE;
	}

	if (texture_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture_sampler, nullptr);
		texture_sampler = VK_NULL_HANDLE;
	}
	if (texture_image_view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, texture_image_view, nullptr);
		texture_image_view = VK_NULL_HANDLE;
	}
	if (texture_image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture_image, texture_allocation);
		texture_image = VK_NULL_HANDLE;
		texture_allocation = VK_NULL_HANDLE;
	}

	if (uniform_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, uniform_buffer, uniform_allocation);
		uniform_buffer = VK_NULL_HANDLE;
		uniform_allocation = VK_NULL_HANDLE;
		uniform_mapped = nullptr;
	}
	if (index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
		index_buffer = VK_NULL_HANDLE;
		index_allocation = VK_NULL_HANDLE;
	}
	if (vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
		vertex_buffer = VK_NULL_HANDLE;
		vertex_allocation = VK_NULL_HANDLE;
	}
}

void update(double time) {
	auto& context = graphics::internal::context;

	ImGui::Begin("Lab 3 — Texture Mapping");

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position##cam", &camera_position.x, 0.05f);
		ImGui::DragFloat3("Rotation (pitch/yaw/roll)", &camera_rotation_deg.x, 0.5f);
		ImGui::SliderFloat("FOV (deg)", &camera_fov_deg, 10.0f, 120.0f);
		ImGui::DragFloat("Near", &camera_near, 0.01f, 0.01f, 10.0f);
		ImGui::DragFloat("Far", &camera_far, 1.0f, 1.0f, 1000.0f);
	}

	if (ImGui::CollapsingHeader("Objects", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Auto rotate Y", &auto_rotate);
		for (uint32_t i = 0; i < OBJECT_COUNT; ++i) {
			ImGui::PushID(static_cast<int>(i));
			ImGui::Text("Cube %u", i);
			ImGui::DragFloat3("Position", &objects[i].position.x, 0.01f);
			ImGui::DragFloat3("Rotation (deg)", &objects[i].rotation_deg.x, 1.0f);
			ImGui::DragFloat3("Scale", &objects[i].scale.x, 0.01f, 0.01f, 10.0f);
			ImGui::PopID();
		}
	}

	if (ImGui::CollapsingHeader("Directional Light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Direction", &light_direction.x, 0.01f);
		ImGui::ColorEdit3("Color##light", &light_color.x);
		ImGui::SliderFloat("Intensity", &light_intensity, 0.0f, 5.0f);
	}

	if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient color", &ambient_color.x);
	}

	if (ImGui::CollapsingHeader("Material (Blinn-Phong)", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Text("Albedo: textures/cat.png");
		ImGui::ColorEdit3("Specular color", &material_specular.x);
		ImGui::SliderFloat("Shininess", &material_shininess, 1.0f, 256.0f);
	}

	ImGui::End();

	// Camera: позиция + поворот (pitch/yaw/roll) → lookAt
	const float pitch = glm::radians(camera_rotation_deg.x);
	const float yaw = glm::radians(camera_rotation_deg.y);
	const float roll = glm::radians(camera_rotation_deg.z);

	glm::vec3 forward;
	forward.x = cosf(pitch) * sinf(yaw);
	forward.y = sinf(pitch);
	forward.z = cosf(pitch) * cosf(yaw);
	forward = glm::normalize(forward);

	glm::vec3 world_up(0.0f, 1.0f, 0.0f);
	glm::vec3 right = glm::normalize(glm::cross(forward, world_up));
	if (glm::length(right) < 1e-5f) {
		right = glm::vec3(1.0f, 0.0f, 0.0f);
	}
	glm::vec3 up = glm::normalize(glm::cross(right, forward));

	// roll вокруг forward
	const float c = cosf(roll);
	const float s = sinf(roll);
	up = glm::normalize(c * up + s * right);

	const glm::mat4 view = glm::lookAt(camera_position, camera_position + forward, up);

	const float aspect =
		context.swapchain_extent.width /
		static_cast<float>(context.swapchain_extent.height);

	glm::mat4 proj = glm::perspectiveRH_ZO(
		glm::radians(camera_fov_deg), aspect, camera_near, camera_far);
	proj[1][1] *= -1.0f;

	glm::vec3 light_dir_n = light_direction;
	if (glm::length(light_dir_n) < 1e-5f) {
		light_dir_n = glm::vec3(0.0f, -1.0f, 0.0f);
	} else {
		light_dir_n = glm::normalize(light_dir_n);
	}

	for (uint32_t i = 0; i < OBJECT_COUNT; ++i) {
		UniformBufferObject ubo{};

		// Model
		glm::mat4 model = glm::mat4(1.0f);
		model = glm::translate(model, objects[i].position);

		glm::vec3 rotation = objects[i].rotation_deg;
		if (auto_rotate) {
			rotation.y += static_cast<float>(time) * (40.0f + 10.0f * static_cast<float>(i));
		}
		model = glm::rotate(model, glm::radians(rotation.x), glm::vec3(1.0f, 0.0f, 0.0f));
		model = glm::rotate(model, glm::radians(rotation.y), glm::vec3(0.0f, 1.0f, 0.0f));
		model = glm::rotate(model, glm::radians(rotation.z), glm::vec3(0.0f, 0.0f, 1.0f));
		model = glm::scale(model, objects[i].scale);

		memcpy(ubo.model, &model[0][0], sizeof(ubo.model));
		memcpy(ubo.view, &view[0][0], sizeof(ubo.view));
		memcpy(ubo.proj, &proj[0][0], sizeof(ubo.proj));

		ubo.cameraPos[0] = camera_position.x;
		ubo.cameraPos[1] = camera_position.y;
		ubo.cameraPos[2] = camera_position.z;
		ubo.cameraPos[3] = 1.0f;

		ubo.lightDirection[0] = light_dir_n.x;
		ubo.lightDirection[1] = light_dir_n.y;
		ubo.lightDirection[2] = light_dir_n.z;
		ubo.lightDirection[3] = 0.0f;

		ubo.lightColor[0] = light_color.x;
		ubo.lightColor[1] = light_color.y;
		ubo.lightColor[2] = light_color.z;
		ubo.lightColor[3] = light_intensity;

		ubo.ambientColor[0] = ambient_color.x;
		ubo.ambientColor[1] = ambient_color.y;
		ubo.ambientColor[2] = ambient_color.z;
		ubo.ambientColor[3] = 1.0f;

		ubo.specular[0] = material_specular.x;
		ubo.specular[1] = material_specular.y;
		ubo.specular[2] = material_specular.z;
		ubo.specular[3] = material_shininess;

		// слот i динамического UBO
		auto* dst = static_cast<uint8_t*>(uniform_mapped) + i * ubo_aligned_size;
		memcpy(dst, &ubo, sizeof(ubo));
	}
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	vkResetCommandBuffer(fd.command_buffer, 0);

	VkCommandBufferBeginInfo begin_info{};
	begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	VkClearValue clear_values[2]{};
	clear_values[0].color = { { 0.08f, 0.08f, 0.1f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	VkRenderPassBeginInfo rp_begin{};
	rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	rp_begin.renderPass = context.render_pass;
	rp_begin.framebuffer = fd.framebuffer;
	rp_begin.renderArea.offset = { 0, 0 };
	rp_begin.renderArea.extent = context.swapchain_extent;
	rp_begin.clearValueCount = 2;
	rp_begin.pClearValues = clear_values;

	vkCmdBeginRenderPass(fd.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline);

	VkViewport viewport{};
	viewport.x = 0.0f;
	viewport.y = 0.0f;
	viewport.width = static_cast<float>(context.swapchain_extent.width);
	viewport.height = static_cast<float>(context.swapchain_extent.height);
	viewport.minDepth = 0.0f;
	viewport.maxDepth = 1.0f;
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

	VkRect2D scissor{};
	scissor.offset = { 0, 0 };
	scissor.extent = context.swapchain_extent;
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	VkBuffer vertex_buffers[] = { vertex_buffer };
	VkDeviceSize offsets[] = { 0 };
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertex_buffers, offsets);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);

	const uint32_t index_count =
		static_cast<uint32_t>(sizeof(cube_indices) / sizeof(cube_indices[0]));

	// один descriptor set, сдвиг UBO задаётся dynamic offset
	for (uint32_t i = 0; i < OBJECT_COUNT; ++i) {
		const uint32_t dynamic_offset = static_cast<uint32_t>(i * ubo_aligned_size);
		vkCmdBindDescriptorSets(
			fd.command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_layout,
			0, 1, &descriptor_set,
			1, &dynamic_offset
		);

		vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
