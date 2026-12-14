#include "application.hpp"
#include <cstdint>
#include <cstring>
#include <imgui.h>
#include <vk_mem_alloc.h>
#include <fstream>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

const float cube_vertices[] = {
	// x,    y,    z
	-0.5f, -0.5f, -0.5f, // 0
	 0.5f, -0.5f, -0.5f, // 1
	 0.5f,  0.5f, -0.5f, // 2
	-0.5f,  0.5f, -0.5f, // 3
	-0.5f, -0.5f,  0.5f, // 4
	 0.5f, -0.5f,  0.5f, // 5
	 0.5f,  0.5f,  0.5f, // 6
	-0.5f,  0.5f,  0.5f, // 7
};

const uint32_t cube_indices[] = {
	// задняя грань (z = -0.5)
	0, 1, 2,  2, 3, 0,
	// передняя (z = +0.5)
	4, 6, 5,  6, 4, 7,
	// низ (y = -0.5)
	0, 5, 1,  5, 0, 4,
	// верх (y = +0.5)
	3, 2, 6,  6, 7, 3,
	// лево (x = -0.5)
	0, 3, 7,  7, 4, 0,
	// право (x = +0.5)
	1, 5, 6,  6, 2, 1,
};

struct UniformBufferObject {
	float model[16];
	float view[16];
	float proj[16];
};

namespace application {

VkBuffer vertex_buffer = VK_NULL_HANDLE; // коробка с данными под GPU
VmaAllocation vertex_allocation = VK_NULL_HANDLE; // ячейка памяти, куда положена коробка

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

// Состояние UI / сцены (тройка: смена проекции и трансформаций)
bool use_perspective = true;
glm::vec3 cube_position = glm::vec3(0.0f);
glm::vec3 cube_rotation_deg = glm::vec3(0.0f); // градусы
glm::vec3 cube_scale = glm::vec3(1.0f);
bool auto_rotate = true;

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
	ubo_binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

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

	// --- vertex input: 3 float = position ---
	VkVertexInputBindingDescription binding{};
	binding.binding = 0;
	binding.stride = sizeof(float) * 3;
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attribute{};
	attribute.binding = 0;
	attribute.location = 0;
	attribute.format = VK_FORMAT_R32G32B32_SFLOAT;
	attribute.offset = 0;

	VkPipelineVertexInputStateCreateInfo vertex_input{};
	vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertex_input.vertexBindingDescriptionCount = 1;
	vertex_input.pVertexBindingDescriptions = &binding;
	vertex_input.vertexAttributeDescriptionCount = 1;
	vertex_input.pVertexAttributeDescriptions = &attribute;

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

	ImGui::ShowDemoWindow();

	ImGui::Begin("Lab 1 Controls");
	ImGui::Text("Projection");
	if (ImGui::RadioButton("Perspective", use_perspective)) {
		use_perspective = true;
	}
	ImGui::SameLine();
	if (ImGui::RadioButton("Orthographic", !use_perspective)) {
		use_perspective = false;
	}

	ImGui::Separator();
	ImGui::Text("Transforms");
	ImGui::DragFloat3("Position", &cube_position.x, 0.01f);
	ImGui::DragFloat3("Rotation (deg)", &cube_rotation_deg.x, 1.0f);
	ImGui::DragFloat3("Scale", &cube_scale.x, 0.01f, 0.01f, 10.0f);
	ImGui::Checkbox("Auto rotate Y", &auto_rotate);
	ImGui::End();

	UniformBufferObject ubo{};

	// Model: перенос * поворот * масштаб (+ автоповорот по желанию)
	glm::mat4 model = glm::mat4(1.0f);
	model = glm::translate(model, cube_position);

	glm::vec3 rotation = cube_rotation_deg;
	if (auto_rotate) {
		rotation.y += static_cast<float>(time) * 50.0f; // градусы
	}
	model = glm::rotate(model, glm::radians(rotation.x), glm::vec3(1.0f, 0.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation.y), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation.z), glm::vec3(0.0f, 0.0f, 1.0f));
	model = glm::scale(model, cube_scale);

	const glm::vec3 eye(2.0f, 2.0f, 2.0f);
	const glm::vec3 center(0.0f, 0.0f, 0.0f);

	glm::mat4 view = glm::lookAt(eye, center, glm::vec3(0.0f, 1.0f, 0.0f));

	const float aspect =
		context.swapchain_extent.width /
		static_cast<float>(context.swapchain_extent.height);

	// RH_ZO: правая система координат, глубина 0..1 под Vulkan
	// (обычный glm::ortho из-за глубины OpenGL давал пустой экран)
	glm::mat4 proj(1.0f);
	if (use_perspective) {
		proj = glm::perspectiveRH_ZO(glm::radians(45.0f), aspect, 0.1f, 100.0f);
	} else {
		const float distance = glm::length(eye - center);
		const float half_height = distance * tan(glm::radians(45.0f) * 0.5f);
		proj = glm::orthoRH_ZO(
			-half_height * aspect, half_height * aspect,
			-half_height, half_height,
			0.1f, 100.0f
		);
	}

	// В Vulkan ось Y вниз — переворачиваем
	proj[1][1] *= -1.0f;

	memcpy(ubo.model, &model[0][0], sizeof(ubo.model));
	memcpy(ubo.view, &view[0][0], sizeof(ubo.view));
	memcpy(ubo.proj, &proj[0][0], sizeof(ubo.proj));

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
	clear_values[0].color = { { 0.1f, 0.1f, 0.15f, 1.0f } }; // фон
	clear_values[1].depthStencil = { 1.0f, 0 };               // глубина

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