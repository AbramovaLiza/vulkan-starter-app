#version 450

layout(binding = 0) uniform UniformBufferObject {
	mat4 model;
	mat4 view;
	mat4 proj;
	mat4 lightSpace;
	vec4 cameraPos;       // xyz
	vec4 lightDirection;  // xyz — направление лучей света в мире
	vec4 lightColor;      // rgb * intensity (уже умножено на CPU) или rgb, w = intensity
	vec4 ambientColor;    // rgb ambient
	vec4 specular;        // rgb specular color, w = shininess
} ubo;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord; // текстурные координаты

layout(location = 0) out vec3 fragPosWorld;
layout(location = 1) out vec3 fragNormalWorld;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 3) out vec4 fragPosLightSpace;

void main() {
	vec4 worldPos = ubo.model * vec4(inPosition, 1.0);
	fragPosWorld = worldPos.xyz;

	// Нормаль в мировое пространство (учитывает неравномерный scale)
	mat3 normalMatrix = transpose(inverse(mat3(ubo.model)));
	fragNormalWorld = normalize(normalMatrix * inNormal);
	fragTexCoord = inTexCoord;
	fragPosLightSpace = ubo.lightSpace * worldPos;

	gl_Position = ubo.proj * ubo.view * worldPos;
}
