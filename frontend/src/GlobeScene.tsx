import { Suspense, useEffect, useMemo, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Html, useTexture } from '@react-three/drei'
import { AdditiveBlending, BackSide, Color, MathUtils, Vector3, type Group, type ShaderMaterial } from 'three'

const radius = 1.57
const latitude = MathUtils.degToRad(24.8607)
const longitude = MathUtils.degToRad(67.0011 - 57)
const karachi: [number, number, number] = [
  radius * 1.018 * Math.cos(latitude) * Math.sin(longitude),
  radius * 1.018 * Math.sin(latitude),
  radius * 1.018 * Math.cos(latitude) * Math.cos(longitude),
]
const vertexShader = `
varying vec2 vUv;
varying vec3 vNormal;
varying vec3 vView;
void main() {
  vUv = uv;
  vec4 p = modelViewMatrix * vec4(position, 1.0);
  vNormal = normalize(normalMatrix * normal);
  vView = normalize(-p.xyz);
  gl_Position = projectionMatrix * p;
}`
const earthShader = `
uniform sampler2D map;
uniform float time;
varying vec2 vUv;
varying vec3 vNormal;
varying vec3 vView;
void main() {
  vec2 uv = vec2(fract(vUv.x + 0.40833),vUv.y);
  vec3 normal = normalize(vNormal);
  vec3 viewDir = normalize(vView);
  vec3 lightDir = normalize(vec3(-.62,.45,.82));
  float lightDot = dot(normal, lightDir);
  float day = smoothstep(-.16,.52,lightDot);
  float limb = pow(1.0 - max(dot(normal,viewDir),0.0),3.2);
  vec3 field = texture2D(map, uv).rgb;
  float wave = sin((uv.x*12.0 + sin(uv.y*16.0)*.32) * 6.283 - time*.06 + sin(uv.y*53.)*.48);
  float cloud = smoothstep(.74,1.,wave) * smoothstep(.0,.3,sin(uv.y*44.+uv.x*6.)) * day;
  vec3 surface = field * (.28 + day*.94);
  vec3 night = vec3(.014,.04,.11) + field * .08;
  vec3 tone = mix(night, surface, day);
  tone += vec3(.04,.11,.18) * cloud;
  tone += vec3(.18,.66,1.) * limb * (.18 + day*.42);
  tone += vec3(.42,.74,1.) * pow(day, 7.0) * .06;
  gl_FragColor = vec4(tone,1.);
}`
const atmosphereShader = `
varying vec3 vNormal;
varying vec3 vView;
void main() {
  vec3 normal = normalize(vNormal);
  vec3 viewDir = normalize(vView);
  float rim = pow(1.0 - abs(dot(normal,viewDir)), 2.7);
  vec3 color = mix(vec3(.08,.34,.85), vec3(.34,.85,1.), rim);
  gl_FragColor = vec4(color, rim * .50);
}`

function FrameBudget({ active }: { active: boolean }) {
  const invalidate = useThree(state => state.invalidate)
  useEffect(() => {
    if (!active) return
    invalidate()
    const timer = window.setInterval(() => { if (!document.hidden) invalidate() }, 1000 / 30)
    return () => window.clearInterval(timer)
  }, [active, invalidate])
  return null
}

function Model({ setReady, lightweight }: { setReady: (value: boolean) => void; lightweight: boolean }) {
  const globe = useRef<Group>(null)
  const material = useRef<ShaderMaterial>(null)
  const stars = useRef<Group>(null)
  const rendered = useRef(false)
  const time = useRef(0)
  const { gl } = useThree()
  const map = useTexture('/earth-map.webp')
  const uniforms = useMemo(() => ({ map: { value: map }, time: { value: 0 } }), [map])
  const target = useMemo(() => new Vector3(), [])
  const coordinates = useMemo(() => {
    const count = lightweight ? 85 : 220
    const points = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      const azimuth = i * 2.399963
      const vertical = (i + .5) / count * 2 - 1
      const radial = (1 - vertical ** 2) ** .5
      const distance = 1.75 + ((i * 47) % 100) / 100 * 1.05
      points.set([Math.cos(azimuth) * radial * distance, vertical * distance, Math.sin(azimuth) * radial * distance], i * 3)
    }
    return points
  }, [lightweight])
  useEffect(() => {
    const lost = () => { rendered.current = false; setReady(false) }
    gl.domElement.addEventListener('webglcontextlost', lost)
    return () => {
      lost()
      gl.domElement.removeEventListener('webglcontextlost', lost)
    }
  }, [gl, setReady])
  useFrame(({ pointer, camera }, frameDelta) => {
    const delta = Math.min(frameDelta, .08)
    if (!rendered.current && !gl.getContext().isContextLost()) {
      rendered.current = true
      setReady(true)
    }
    time.current += delta
    const elapsed = time.current
    if (globe.current) {
      globe.current.rotation.x = MathUtils.damp(globe.current.rotation.x, .402 - pointer.y * .075, 2.4, delta)
      globe.current.rotation.y = MathUtils.damp(globe.current.rotation.y, pointer.x * .2 + Math.sin(elapsed * .18) * .055, 2.2, delta)
    }
    if (stars.current) {
      stars.current.rotation.z = elapsed * .01
      stars.current.rotation.y = elapsed * .006
    }
    if (material.current) material.current.uniforms.time.value = elapsed
    camera.position.lerp(target.set(pointer.x * .11, pointer.y * .085, 5.85), 1 - Math.exp(-1.8 * delta))
    camera.lookAt(0, 0, 0)
  })
  return <>
    <group ref={stars}><points>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[coordinates, 3]} /></bufferGeometry>
      <pointsMaterial size={.012} color={new Color('#7fddff')} transparent opacity={.48} depthWrite={false} />
    </points></group>
    <group ref={globe} rotation={[.402, 0, 0]}>
      <mesh><sphereGeometry args={[radius, lightweight ? 56 : 80, lightweight ? 40 : 56]} /><shaderMaterial ref={material} vertexShader={vertexShader} fragmentShader={earthShader} uniforms={uniforms} /></mesh>
      <mesh><sphereGeometry args={[radius * 1.028, lightweight ? 48 : 64, lightweight ? 32 : 48]} /><shaderMaterial transparent depthWrite={false}
        vertexShader={vertexShader}
        fragmentShader={`varying vec3 vNormal; varying vec3 vView;
          void main() { float edge = pow(1.0-max(dot(normalize(vNormal),normalize(vView)),0.),5.);
          gl_FragColor=vec4(.22,.72,.98,edge*.30); }`} /></mesh>
      <mesh renderOrder={2}><sphereGeometry args={[radius * 1.085, lightweight ? 40 : 56, lightweight ? 28 : 40]} />
        <shaderMaterial transparent depthWrite={false} side={BackSide} blending={AdditiveBlending}
          vertexShader={vertexShader} fragmentShader={atmosphereShader} /></mesh>
      <Html position={karachi} center zIndexRange={[2, 1]} style={{ pointerEvents: 'none' }}><span className="scene-pin" aria-hidden="true"><i /> Karachi</span></Html>
    </group>
  </>
}

export default function GlobeScene({ visible, setReady }: { visible: boolean; setReady: (value: boolean) => void }) {
  const lightweight = useMemo(() => window.matchMedia('(max-width: 800px), (pointer: coarse)').matches || navigator.hardwareConcurrency <= 4, [])
  return <Canvas dpr={[1, lightweight ? 1.15 : 1.45]} frameloop={visible ? 'demand' : 'never'} camera={{ position: [0, 0, 5.85], fov: 42 }}
    gl={{ alpha: true, antialias: true, powerPreference: 'low-power' }} fallback={null}>
    <FrameBudget active={visible} />
    <Suspense fallback={null}><Model setReady={setReady} lightweight={lightweight} /></Suspense>
  </Canvas>
}
