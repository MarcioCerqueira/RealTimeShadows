#version 450 core

layout(location = 0) out vec4 fragColor;
uniform sampler2D shadowMap;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform int useTextureForColoring;
uniform int useMeshColor;
in vec3 vPosEye;
in vec3 vNormalEye;
in vec4 vShadowCoord;
in vec3 vTexCoord;
in vec3 vMeshColor;
uniform vec3 lightPosition;
uniform vec2 shadowMapStep;
uniform float shadowIntensity;
uniform float depthThreshold;
uniform int shadowMapWidth;
uniform int shadowMapHeight;
uniform int maxSearch;
uniform int SMSR;
uniform int RSMSS;
uniform int kernelOrder;
uniform int penumbraSize;
float newDepth;

vec4 computeDiscontinuity(vec4 shadowCoord) 
{

	vec4 dir = vec4(0.0, 0.0, 0.0, 0.0);
	//x = left; y = right; z = bottom; w = top
	
	shadowCoord.x -= shadowMapStep.x;
	float distanceFromLight = texture(shadowMap, shadowCoord.st).z;
	dir.x = (shadowCoord.z <= distanceFromLight) ? 1.0 : 0.0; 
	
	shadowCoord.x += 2.0 * shadowMapStep.x;
	distanceFromLight = texture(shadowMap, shadowCoord.st).z;
	dir.y = (shadowCoord.z <= distanceFromLight) ? 1.0 : 0.0; 
	
	shadowCoord.x -= shadowMapStep.x;
	shadowCoord.y += shadowMapStep.y;
	distanceFromLight = texture(shadowMap, shadowCoord.st).z;
	dir.z = (shadowCoord.z <= distanceFromLight) ? 1.0 : 0.0; 
	
	shadowCoord.y -= 2.0 * shadowMapStep.y;
	distanceFromLight = texture(shadowMap, shadowCoord.st).z;
	dir.w = (shadowCoord.z <= distanceFromLight) ? 1.0 : 0.0; 
	
	return abs(dir - 1.0);

}

float computeRelativeDistance(vec4 shadowCoord, vec2 dir, float c)
{

	vec4 tempShadowCoord = shadowCoord;
	float foundSilhouetteEnd = 0.0;
	float distance = 0.0;
	vec2 step = dir * shadowMapStep;
	tempShadowCoord.xy += step;
	
	for(int it = 0; it < maxSearch; it++) {
		
		float distanceFromLight = texture(shadowMap, tempShadowCoord.st).z;

		//To solve incorrect shadowing due to depth accuracy, we use a depth threshold/bias
		if(abs(tempShadowCoord.z - distanceFromLight) < depthThreshold)
			tempShadowCoord.z -= depthThreshold;

		float center = (tempShadowCoord.z <= distanceFromLight) ? 1.0 : 0.0; 
		bool isCenterUmbra = !bool(center);
		
		if(isCenterUmbra) {
			foundSilhouetteEnd = 1.0;
			break;
		} else {
			vec4 d = computeDiscontinuity(tempShadowCoord);
			if((d.r + d.g + d.b + d.a) == 0.0) break;
		}

		distance++;
		tempShadowCoord.xy += step;
		
	}
	
	distance = distance + (1.0 - c);
	return mix(-distance, distance, foundSilhouetteEnd);

}

vec4 computeRelativeDistance(vec4 shadowCoord, vec2 c)
{
	
	float dl = computeRelativeDistance(shadowCoord, vec2(-1, 0), (1.0 - c.x));
	float dr = computeRelativeDistance(shadowCoord, vec2(1, 0), c.x);
	float db = computeRelativeDistance(shadowCoord, vec2(0, -1), (1.0 - c.y));
	float dt = computeRelativeDistance(shadowCoord, vec2(0, 1), c.y);
	return vec4(dl, dr, db, dt);

}

float normalizeRelativeDistance(vec2 dist) {

	float T = 1;
	if(dist.x < 0.0 && dist.y < 0.0) T = 0;
	if(dist.x > 0.0 && dist.y > 0.0) T = -2;
	
	float length = min(abs(dist.x) + abs(dist.y), float(maxSearch));
	return abs(max(T * dist.x, T * dist.y))/length;

}

vec2 normalizeRelativeDistance(vec4 dist)
{

	vec2 r;
	r.x = normalizeRelativeDistance(vec2(dist.x, dist.y));
	r.y = normalizeRelativeDistance(vec2(dist.z, dist.w));
	return r;

}

float revectorizeShadow(vec2 r)
{

	if((r.x * r.y > 0) && (1.0 - r.x > r.y)) return shadowIntensity;
	else return 1.0;

}

float computeShadowFromSMSR(vec4 shadowCoord) 
{

	float distanceFromLight = texture(shadowMap, shadowCoord.st).z;		
	float shadow = (shadowCoord.z <= distanceFromLight) ? 1.0 : 0.0; 
	if(shadow == 0.0) return shadowIntensity;
	
	vec4 d = computeDiscontinuity(shadowCoord);
	if((d.r + d.g + d.b + d.a) == 0.0) return 1.0;
	else if((d.r + d.g) == 2.0 || (d.b + d.a) == 2.0) return shadowIntensity;

	vec2 c = fract(vec2(shadowCoord.x * float(shadowMapWidth), shadowCoord.y * float(shadowMapHeight)));
	vec4 dist = computeRelativeDistance(shadowCoord, c);
	vec2 r = normalizeRelativeDistance(dist);
	return revectorizeShadow(r);

}

float computeShadowFromRPCF(vec4 normalizedLightCoord) 
{
	
	float shadow;
	float incrWidth = 1.0/float(shadowMapWidth);
	float incrHeight = 1.0/float(shadowMapHeight);
	float illuminationCount = 0.0;
	float offset = float(penumbraSize);
	float stepSize = 2 * offset/float(kernelOrder);
	float distanceFromLight;
	vec4 discontinuity = vec4(0.0);
	int count = 0;
	
	for(float w = -offset; w <= offset; w += stepSize) {
		for(float h = -offset; h <= offset; h += stepSize) {
			
			distanceFromLight = texture(shadowMap, vec2(normalizedLightCoord.s + w * incrWidth, normalizedLightCoord.t + h * incrHeight)).z;
			float shadow = (normalizedLightCoord.z <= distanceFromLight) ? 1.0 : shadowIntensity;
			
			if(shadow == 1.0) {
				
				vec4 sampleLightCoord = vec4(normalizedLightCoord.x + w * incrWidth, normalizedLightCoord.y + h * incrHeight, normalizedLightCoord.zw);
				vec4 d = computeDiscontinuity(sampleLightCoord);
				
				if((d.r + d.g + d.b + d.a) == 0.0) {
						
					illuminationCount++;

				} else {

					vec2 subCoord = fract(vec2(sampleLightCoord.x * float(shadowMapWidth), sampleLightCoord.y * float(shadowMapHeight)));
					vec4 discontinuitySpace = computeRelativeDistance(sampleLightCoord, subCoord);
					vec2 r = normalizeRelativeDistance(discontinuitySpace);
					illuminationCount += revectorizeShadow(r);

				}

			} else {

				illuminationCount += shadowIntensity;

			}

			count++;

		}
				
	}
	
	shadow = illuminationCount/float(count);
	return shadow;
	
}

vec4 computeAlbedo() {
    if (useTextureForColoring == 1) {
        if (vTexCoord.b > 0.99 && vTexCoord.b < 1.001) {
            return texture(texture0, vTexCoord.rg);
        } else if (vTexCoord.b > 1.999 && vTexCoord.b < 2.001) {
            return texture(texture1, vTexCoord.rg);
        } else if (vTexCoord.b > 2.999 && vTexCoord.b < 3.001) {
            return texture(texture2, vTexCoord.rg);
        }
        return vec4(vMeshColor, 1.0);
    } else if (useMeshColor == 1) {
        return vec4(vMeshColor, 1.0);
    }
    return vec4(0.04, 0.04, 0.04, 1.0);
}

vec4 shadePhong(vec3 posEye, vec3 normalEye, vec3 L, float shadow) {
    const vec4 lightAmbient = vec4(0.4, 0.4, 0.4, 1.0);
    const vec4 lightDiffuse = vec4(0.5, 0.5, 0.5, 1.0);
    const vec4 lightSpecular = vec4(0.25, 0.25, 0.25, 1.0);
    float specShadow = shadow - shadowIntensity;

    vec3 E = normalize(-posEye);
    vec3 R = normalize(-reflect(L, normalEye));

    vec4 Idiff = lightDiffuse * max(dot(normalEye, L), 0.0);
    vec4 Ispec = specShadow * lightSpecular * pow(max(dot(R, E), 0.0), 3.0);
    return shadow * computeAlbedo() * (Idiff + Ispec + lightAmbient);
}

void main() {
    vec3 N = normalize(vNormalEye);
    vec3 L = normalize(lightPosition - vPosEye);
    vec3 shadowN = gl_FrontFacing ? N : -N;
    float shadow = (dot(shadowN, L) <= 0.0) ? shadowIntensity : 1.0;

    if (vShadowCoord.w > 0.0 && shadow == 1.0) {
        vec4 normalizedLightCoord = vShadowCoord / vShadowCoord.w;
        if (SMSR == 1) {
            shadow = computeShadowFromSMSR(normalizedLightCoord);
        } else {
            shadow = computeShadowFromRPCF(normalizedLightCoord);
        }
    }

    fragColor = shadePhong(vPosEye, N, L, shadow);
}
