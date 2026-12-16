#include "application.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <imgui.h>
#include <vk_mem_alloc.h>
#include <fstream>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

// Позиция + нормаль (нормали граней куба генерируются процедурно)
struct Vertex {
	float px, py, pz;
	float nx, ny, nz;
};

// 24 вершины: по 4 на грань с одинаковой нормалью грани
const Vertex cube_vertices[] = {
	// задняя (z = -0.5), нормаль -Z
	{-0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f},
	{ 0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f},
	{ 0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f},
	{-0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f},
	// передняя (z = +0.5), нормаль +Z
	{-0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f},
	{ 0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f},
	{ 0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f},
	{-0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f},
	// низ (y = -0.5), нормаль -Y
	{-0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f},
	{ 0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f},
	{ 0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f},
	{-0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f},
	// верх (y = +0.5), нормаль +Y
	{-0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f},
	{ 0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f},
	{ 0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f},
	{-0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f},
	// лево (x = -0.5), нормаль -X
	{-0.5f, -0.5f, -0.5f, -1.0f,  0.0f,  0.0f},
	{-0.5f,  0.5f, -0.5f, -1.0f,  0.0f,  0.0f},
	{-0.5f,  0.5f,  0.5f, -1.0f,  0.0f,  0.0f},
	{-0.5f, -0.5f,  0.5f, -1.0f,  0.0f,  0.0f},
	// право (x = +0.5), нормаль +X
	{ 0.5f, -0.5f, -0.5f,  1.0f,  0.0f,  0.0f},
	{ 0.5f,  0.5f, -0.5f,  1.0f,  0.0f,  0.0f},
	{ 0.5f,  0.5f,  0.5f,  1.0f,  0.0f,  0.0f},
	{ 0.5f, -0.5f,  0.5f,  1.0f,  0.0f,  0.0f},
};

const uint32_t cube_indices[] = {
	0, 1, 2,  2, 3, 0,       // задняя
	4, 6, 5,  6, 4, 7,       // передняя
	8, 10, 9,  10, 8, 11,    // низ
	12, 13, 14,  14, 15, 12, // верх
	16, 17, 18,  18, 19, 16, // лево
	20, 23, 22,  22, 21, 20, // право
};

// std140-совместимый UBO (все vec4 / mat4 выровнены на 16 байт)
struct UniformBufferObject {
	float model[16];
	float view[16];
	float proj[16];
	float cameraPos[4];
	float lightDirection[4];
	float lightColor[4];   // rgb + intensity в w
	float ambientColor[4];
	float albedo[4];
	float specular[4];     // rgb + shininess в w
};

namespace application {

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;

VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = VK_NULL_HANDLE;
void* uniform_mapped = nullptr;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

VkPipeline graphics_pipeline = VK_NULL_HANDLE;

// Камера
glm::vec3 camera_position = glm::vec3(2.0f, 2.0f, 2.0f);
// pitch/yaw так, чтобы с (2,2,2) смотреть в начало координат
glm::vec3 camera_rotation_deg = glm::vec3(-35.264f, -135.0f, 0.0f); // pitch, yaw, roll
float camera_fov_deg = 45.0f;
float camera_near = 0.1f;
float camera_far = 100.0f;

// Модель
glm::vec3 cube_position = glm::vec3(0.0f);
glm::vec3 cube_rotation_deg = glm::vec3(0.0f);
glm::vec3 cube_scale = glm::vec3(1.0f);
bool auto_rotate = true;

// Направленный свет
glm::vec3 light_direction = glm::vec3(-0.5f, -1.0f, -0.3f);
glm::vec3 light_color = glm::vec3(1.0f, 1.0f, 1.0f);
float light_intensity = 1.0f;

// Ambient + материал (Блинн-Фонг) 
glm::vec3 ambient_color = glm::vec3(0.1f, 0.1f, 0.12f);
glm::vec3 material_albedo = glm::vec3(0.8f, 0.35f, 0.25f);
glm::vec3 material_specular = glm::vec3(1.0f, 1.0f, 1.0f);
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

bool initialize() {
	auto& context = graphics::internal::context;

	// --- vertex buffer ---
	VkBufferCreateInfo vb_info{};
	vb_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	vb_info.size = sizeof(cube_vertices);
	vb_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
	VmaAllocationCreateInfo vb_alloc{};
	vb_alloc.usage = VMA_MEMORY_USAGE_AUTO;
	vb_alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
	                 VMA_ALLOCATION_CREATE_MAPPED_BIT;
	if (vmaCreateBuffer(context.allocator, &vb_info, &vb_alloc,
	                    &vertex_buffer, &vertex_allocation, nullptr) != VK_SUCCESS) {
		return false;
	}
	void* vertex_data = nullptr;
	vmaMapMemory(context.allocator, vertex_allocation, &vertex_data);
	memcpy(vertex_data, cube_vertices, sizeof(cube_vertices));
	vmaUnmapMemory(context.allocator, vertex_allocation);

	// --- index buffer ---
	VkBufferCreateInfo ib_info{};
	ib_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	ib_info.size = sizeof(cube_indices);
	ib_info.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
	VmaAllocationCreateInfo ib_alloc{};
	ib_alloc.usage = VMA_MEMORY_USAGE_AUTO;
	ib_alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
	                 VMA_ALLOCATION_CREATE_MAPPED_BIT;
	if (vmaCreateBuffer(context.allocator, &ib_info, &ib_alloc,
	                    &index_buffer, &index_allocation, nullptr) != VK_SUCCESS) {
		return false;
	}
	void* index_data = nullptr;
	vmaMapMemory(context.allocator, index_allocation, &index_data);
	memcpy(index_data, cube_indices, sizeof(cube_indices));
	vmaUnmapMemory(context.allocator, index_allocation);

	// --- uniform buffer ---
	VkBufferCreateInfo ub_info{};
	ub_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	ub_info.size = sizeof(UniformBufferObject);
	ub_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

	VmaAllocationCreateInfo ub_alloc{};
	ub_alloc.usage = VMA_MEMORY_USAGE_AUTO;
	ub_alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
	                 VMA_ALLOCATION_CREATE_MAPPED_BIT;

	VmaAllocationInfo ub_alloc_info{};
	if (vmaCreateBuffer(context.allocator, &ub_info, &ub_alloc,
	                    &uniform_buffer, &uniform_allocation, &ub_alloc_info) != VK_SUCCESS) {
		return false;
	}
	uniform_mapped = ub_alloc_info.pMappedData;

	// --- descriptor set layout ---
	VkDescriptorSetLayoutBinding ubo_binding{};
	ubo_binding.binding = 0;
	ubo_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	ubo_binding.descriptorCount = 1;
	ubo_binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

	VkDescriptorSetLayoutCreateInfo layout_info{};
	layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	layout_info.bindingCount = 1;
	layout_info.pBindings = &ubo_binding;

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		return false;
	}

	// --- pipeline layout ---
	VkPipelineLayoutCreateInfo pipeline_layout_info{};
	pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	pipeline_layout_info.setLayoutCount = 1;
	pipeline_layout_info.pSetLayouts = &descriptor_set_layout;

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		return false;
	}

	// --- descriptor pool + set ---
	VkDescriptorPoolSize pool_size{};
	pool_size.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	pool_size.descriptorCount = 1;

	VkDescriptorPoolCreateInfo pool_info{};
	pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	pool_info.poolSizeCount = 1;
	pool_info.pPoolSizes = &pool_size;
	pool_info.maxSets = 1;

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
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

	VkWriteDescriptorSet descriptor_write{};
	descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	descriptor_write.dstSet = descriptor_set;
	descriptor_write.dstBinding = 0;
	descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	descriptor_write.descriptorCount = 1;
	descriptor_write.pBufferInfo = &buffer_info;

	vkUpdateDescriptorSets(context.device, 1, &descriptor_write, 0, nullptr);

	// --- shader modules ---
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

	// --- vertex input: position + normal ---
	VkVertexInputBindingDescription binding{};
	binding.binding = 0;
	binding.stride = sizeof(Vertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attributes[2]{};
	attributes[0].binding = 0;
	attributes[0].location = 0;
	attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[0].offset = offsetof(Vertex, px);

	attributes[1].binding = 0;
	attributes[1].location = 1;
	attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[1].offset = offsetof(Vertex, nx);

	VkPipelineVertexInputStateCreateInfo vertex_input{};
	vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertex_input.vertexBindingDescriptionCount = 1;
	vertex_input.pVertexBindingDescriptions = &binding;
	vertex_input.vertexAttributeDescriptionCount = 2;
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

	if (pipeline_result != VK_SUCCESS) {
		return false;
	}

	return true;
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

	ImGui::Begin("Lab 2 — Camera & Lighting");

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position##cam", &camera_position.x, 0.05f);
		ImGui::DragFloat3("Rotation (pitch/yaw/roll)", &camera_rotation_deg.x, 0.5f);
		ImGui::SliderFloat("FOV (deg)", &camera_fov_deg, 10.0f, 120.0f);
		ImGui::DragFloat("Near", &camera_near, 0.01f, 0.01f, 10.0f);
		ImGui::DragFloat("Far", &camera_far, 1.0f, 1.0f, 1000.0f);
	}

	if (ImGui::CollapsingHeader("Model", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position##model", &cube_position.x, 0.01f);
		ImGui::DragFloat3("Rotation (deg)##model", &cube_rotation_deg.x, 1.0f);
		ImGui::DragFloat3("Scale##model", &cube_scale.x, 0.01f, 0.01f, 10.0f);
		ImGui::Checkbox("Auto rotate Y", &auto_rotate);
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
		ImGui::ColorEdit3("Albedo", &material_albedo.x);
		ImGui::ColorEdit3("Specular color", &material_specular.x);
		ImGui::SliderFloat("Shininess", &material_shininess, 1.0f, 256.0f);
	}

	ImGui::End();

	UniformBufferObject ubo{};

	// Model
	glm::mat4 model = glm::mat4(1.0f);
	model = glm::translate(model, cube_position);

	glm::vec3 rotation = cube_rotation_deg;
	if (auto_rotate) {
		rotation.y += static_cast<float>(time) * 50.0f;
	}
	model = glm::rotate(model, glm::radians(rotation.x), glm::vec3(1.0f, 0.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation.y), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation.z), glm::vec3(0.0f, 0.0f, 1.0f));
	model = glm::scale(model, cube_scale);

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

	glm::mat4 view = glm::lookAt(camera_position, camera_position + forward, up);

	const float aspect =
		context.swapchain_extent.width /
		static_cast<float>(context.swapchain_extent.height);

	glm::mat4 proj = glm::perspectiveRH_ZO(
		glm::radians(camera_fov_deg), aspect, camera_near, camera_far);
	proj[1][1] *= -1.0f;

	memcpy(ubo.model, &model[0][0], sizeof(ubo.model));
	memcpy(ubo.view, &view[0][0], sizeof(ubo.view));
	memcpy(ubo.proj, &proj[0][0], sizeof(ubo.proj));

	ubo.cameraPos[0] = camera_position.x;
	ubo.cameraPos[1] = camera_position.y;
	ubo.cameraPos[2] = camera_position.z;
	ubo.cameraPos[3] = 1.0f;

	glm::vec3 light_dir_n = light_direction;
	if (glm::length(light_dir_n) < 1e-5f) {
		light_dir_n = glm::vec3(0.0f, -1.0f, 0.0f);
	} else {
		light_dir_n = glm::normalize(light_dir_n);
	}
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

	ubo.albedo[0] = material_albedo.x;
	ubo.albedo[1] = material_albedo.y;
	ubo.albedo[2] = material_albedo.z;
	ubo.albedo[3] = 1.0f;

	ubo.specular[0] = material_specular.x;
	ubo.specular[1] = material_specular.y;
	ubo.specular[2] = material_specular.z;
	ubo.specular[3] = material_shininess;

	memcpy(uniform_mapped, &ubo, sizeof(ubo));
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
	vkCmdBindDescriptorSets(
		fd.command_buffer,
		VK_PIPELINE_BIND_POINT_GRAPHICS,
		pipeline_layout,
		0, 1, &descriptor_set,
		0, nullptr
	);

	vkCmdDrawIndexed(
		fd.command_buffer,
		static_cast<uint32_t>(sizeof(cube_indices) / sizeof(cube_indices[0])),
		1, 0, 0, 0
	);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
