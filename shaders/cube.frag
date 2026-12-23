#version 450

layout(binding = 0) uniform UniformBufferObject {
	mat4 model;
	mat4 view;
	mat4 proj;
	mat4 lightSpace;
	vec4 cameraPos;
	vec4 lightDirection;
	vec4 lightColor;
	vec4 ambientColor;
	vec4 specular;
} ubo;

layout(binding = 1) uniform sampler2D albedoSampler; // текстура вместо сплошного albedo
layout(binding = 2) uniform sampler2DShadow shadowMap;

layout(location = 0) in vec3 fragPosWorld;
layout(location = 1) in vec3 fragNormalWorld;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) in vec4 fragPosLightSpace;

layout(location = 0) out vec4 outColor;

float calculateShadow(vec4 posLightSpace) {
	vec3 projCoords = posLightSpace.xyz / posLightSpace.w;
	vec2 shadowUV = projCoords.xy * 0.5 + 0.5;

	if (shadowUV.x < 0.0 || shadowUV.x > 1.0 ||
	    shadowUV.y < 0.0 || shadowUV.y > 1.0 ||
	    projCoords.z < 0.0 || projCoords.z > 1.0) {
		return 1.0;
	}

	return texture(shadowMap, vec3(shadowUV, projCoords.z));
}

void main() {
	vec3 N = normalize(fragNormalWorld);
	// Направленный свет: направление от фрагмента к источнику = -direction
	vec3 L = normalize(-ubo.lightDirection.xyz);
	vec3 V = normalize(ubo.cameraPos.xyz - fragPosWorld);
	vec3 H = normalize(L + V);

	vec3 albedo = texture(albedoSampler, fragTexCoord).rgb; // сэмпл albedo по UV
	vec3 light = ubo.lightColor.rgb * ubo.lightColor.a;
	vec3 ambient = ubo.ambientColor.rgb * albedo;

	float NdotL = max(dot(N, L), 0.0);
	vec3 diffuse = NdotL * light * albedo;

	float shininess = max(ubo.specular.a, 1.0);
	float NdotH = max(dot(N, H), 0.0);
	vec3 specular = pow(NdotH, shininess) * light * ubo.specular.rgb;

	float shadow = calculateShadow(fragPosLightSpace);
	outColor = vec4(ambient + shadow * (diffuse + specular), 1.0);
}
