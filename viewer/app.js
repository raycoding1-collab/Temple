// Hōrai-ji viewer. Loads temple.glb (baked occlusion and lantern light per vertex) and draws sky, sea,
// mist and falling petals around it.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

const $ = id => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ------------------------------------------------------------------ content
// eye and target are in the model's own metres: x east, y north, z up
const STOPS = [
  { id: "whole", name: "Whole island", eye: [59, -108, 43], at: [3, -6, 11], text: "The shell rim, head and flippers belong to the turtle. The small one in front carries the far end of the bridge." },
  { id: "hall", name: "Main hall", eye: [21.5, -31, 15.5], at: [-1.5, -4, 14.6], fov: 43, text: "A two-storey hondō with a hip-and-gable roof and a cusped karahafu gable over the entrance. Its stage stands on a lattice of posts and through-ties, as at Kiyomizu-dera." },
  { id: "entrance", name: "Entrance", eye: [4.2, -15.6, 12.3], at: [-.4, -4, 13.5], fov: 54, text: "Folding panelled doors under the karahafu gable, with a bronze incense burner in front. The board reads Hōrai-ji, right to left." },
  { id: "altar", name: "Altar", eye: [.55, -4.7, 11.5], at: [-.05, 2.9, 12.45], fov: 50, text: "Inside the doors, a gilded Buddha sits on a lotus in front of a gold-leaf screen." },
  { id: "pagoda", name: "Pagoda", eye: [2, -14, 29], at: [20.5, 16, 27.5], fov: 48, text: "Five storeys, each narrower than the one below. The gilt finial carries nine rings, and a wind bell hangs at every corner." },
  { id: "eaves", name: "Brackets", eye: [12.5, 6, 14.4], at: [19.8, 14, 19.6], fov: 43, text: "Three-step bracket sets push the eaves out from the wall. Two tiers of rafters sit above, with ochre-painted ends." },
  { id: "gate", name: "Gate", eye: [29, -38.5, 6.4], at: [20, -17, 8.8], fov: 42, text: "A two-storey rōmon with a giant paper lantern and guardian figures behind the bars." },
  { id: "garden", name: "Garden, spring", eye: [13.2, -5, 13], at: [23.5, 9.5, 9.8], fov: 50, text: "Raked gravel, seven stones and cherry trees on the east side." },
  { id: "autumn", name: "Maples, autumn", eye: [-40, -30, 14], at: [-15, -2, 11], fov: 38, text: "Maples turn along the west side, around the bell tower and the waterfall pool." },
  { id: "winter", name: "Crag, winter", eye: [9, 47, 21], at: [-7.5, 10, 16.5], fov: 43, text: "Snow lies on basalt columns and pines to the north. The waterfall starts here." },
  { id: "turtle", name: "Turtle", eye: [31, -76, 5.6], at: [6.5, -36, 8.4], fov: 40, text: "The head is one sculpted form with plated scales, heavy lids and a pine growing on its brow." },
];
const SHOTS = [["hero", "The whole island at dusk"], ["horizon", "From the water, with the moon behind the pagoda"], ["hall", "Main hall and stage"], ["entrance", "Entrance and karahafu gable"], ["altar", "Gilded Buddha inside the main hall"],
  ["pagoda", "Five-storey pagoda"], ["eaves", "Bracket sets under the pagoda eaves"], ["gate", "Gate and arched bridge"], ["garden", "Raked garden in spring"], ["autumn", "Maples and bell tower"],
  ["winter", "Snow on the north side"], ["turtle", "The turtle"], ["night", "Lanterns after dark"]];
const MOODS = {
  dusk: { sun: [18, 240], sunC: "#ffae6e", sunI: 7.8, sky: [["#f4c39a", 0], ["#efb394", .05], ["#c3a3b2", .15], ["#7086b4", .36], ["#2f4a80", 1]], env: .95, far: ["#5f6788", "#8a8aa6", "#a698aa"], haze: "#efb795", snow: "#f0cdbb",
    deep: "#12323c", shal: "#2b6f6c", lamp: 1.1, glow: 2.6, moon: .95, exp: 1.0, back: 1.0, room: 1.25, mist: .55, fly: .35 },
  day: { sun: [40, 238], sunC: "#ffe7c4", sunI: 6.6, sky: [["#e4eef2", 0], ["#c6deec", .08], ["#8ab6de", .3], ["#3d78bd", 1]], env: 1.0, far: ["#7f9fb0", "#9ab8c6", "#a9c2d2"], haze: "#dfeaf0", snow: "#ffffff",
    deep: "#0f4552", shal: "#2f8d88", lamp: .12, glow: 1.0, moon: 0, exp: 1.0, back: .5, room: 2.2, mist: .35, fly: 0 },
  night: { sun: [40, 262], sunC: "#9fb8ff", sunI: 1.25, sky: [["#41557a", 0], ["#293c66", .1], ["#121f42", .4], ["#070e22", 1]], env: .62, far: ["#16223c", "#22305a", "#2c3d66"], haze: "#3b4e74", snow: "#5a6d94",
    deep: "#071622", shal: "#123b46", lamp: 3.0, glow: 3.6, moon: 1.5, exp: 1.6, back: .5, room: .42, mist: .4, fly: 1 },
};
const V = a => new THREE.Vector3(a[0], a[2], -a[1]);

// ------------------------------------------------------------------ page controls that work before the model does
$("stops").innerHTML = STOPS.map((s, i) => `<button id="s-${s.id}" data-i="${i}" aria-pressed="${i === 0}">${s.name}</button>`).join("");
const caption = s => { $("ct").textContent = s.name; $("cp").textContent = s.text; };
caption(STOPS[0]);
$("reel").innerHTML = SHOTS.map(([f, t]) => `<figure><img src="renders/${f}.jpg" alt="${t}" loading="lazy"><figcaption>${t}</figcaption></figure>`).join("");
$("reel").addEventListener("error", e => e.target.closest("figure")?.remove(), true);       // skip a picture that is not there
const step = d => $("reel").scrollBy({ left: d * $("reel").clientWidth, behavior: still ? "auto" : "smooth" });
$("gallery").onclick = () => $("dlg").showModal();
$("close").onclick = () => $("dlg").close();
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);

// ------------------------------------------------------------------ renderer
// match the contrast look of the offline renders: a slope around middle grey and a little more colour, inside AgX
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace("color = agxDefaultContrastApprox( color );",
  "color = agxDefaultContrastApprox( color );\ncolor=max((color-.44)*1.17+.44,0.);{float l=dot(color,vec3(.2126,.7152,.0722));color=max(l+(color-l)*1.08,0.);}");
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
} catch (e) {
  $("msg").textContent = "This browser can't show 3D here, so this is a still render. More are under Renders.";
  $("bar").parentElement.remove();
  throw e;
}
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.shadowMap.autoUpdate = false;
renderer.toneMapping = THREE.AgXToneMapping;
$("stage").append(renderer.domElement);
renderer.domElement.tabIndex = 0;
renderer.domElement.setAttribute("aria-label", "3D view of the temple. Drag to orbit, scroll or pinch to zoom.");

const scene = new THREE.Scene();
let lens = 32;
const camera = new THREE.PerspectiveCamera(32, 1, .3, 5000);
const controls = new OrbitControls(camera, renderer.domElement);
Object.assign(controls, { enableDamping: true, dampingFactor: .06, minDistance: 5, maxDistance: 230, maxPolarAngle: 1.555, rotateSpeed: .55, zoomSpeed: .7, panSpeed: .7 });

const sun = new THREE.DirectionalLight("#fff", 4);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
Object.assign(sun.shadow.camera, { left: -72, right: 72, top: 62, bottom: -62, near: 10, far: 420 });
sun.shadow.bias = -.0004;
sun.shadow.normalBias = .06;
const fill = new THREE.HemisphereLight("#cdd4ff", "#8a6a58", .5);       // stands in for light bounced off sea and mist
scene.add(sun, sun.target, fill);

const U = { time: { value: 0 }, lamp: { value: 1 }, glow: { value: 2 }, sunDir: { value: new THREE.Vector3(0, 1, 0) }, sunC: { value: new THREE.Color() }, haze: { value: new THREE.Color() } };

// ------------------------------------------------------------------ noise helpers
const h2 = (x, y, s) => { let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(s, 1274126177); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
function noise2(x, y, s, wrap = 0) {
  const i = Math.floor(x), j = Math.floor(y); let u = x - i, v = y - j; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
  const w = n => wrap ? ((n % wrap) + wrap) % wrap : n, a = w(i), b = w(i + 1), c = w(j), d = w(j + 1);
  return (h2(a, c, s) * (1 - u) + h2(b, c, s) * u) * (1 - v) + (h2(a, d, s) * (1 - u) + h2(b, d, s) * u) * v;
}
function noiseTex(n, f, oct) {
  // r,g: slope, b: height, a: a second, softer height. Tiles.
  const A = new Float32Array(n * n), B = new Float32Array(n * n), D = new Uint8Array(n * n * 4);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    let a = 1, t = 0, s = 0, s2 = 0;
    for (let o = 0; o < oct; o++) { const k = f << o; s += a * noise2(x / n * k, y / n * k, o + 1, k); if (o < 3) s2 += a * noise2(x / n * k, y / n * k, o + 31, k); t += a; a *= .55; }
    A[y * n + x] = s / t; B[y * n + x] = s2 / 1.85;
  }
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x, dx = A[y * n + (x + 1) % n] - A[y * n + (x + n - 1) % n], dy = A[((y + 1) % n) * n + x] - A[((y + n - 1) % n) * n + x];
    D[i * 4] = 128 + dx * 900; D[i * 4 + 1] = 128 + dy * 900; D[i * 4 + 2] = A[i] * 255; D[i * 4 + 3] = B[i] * 255;
  }
  const t = new THREE.DataTexture(D, n, n); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true;
  return t;
}
const wave = noiseTex(256, 6, 5);

// ------------------------------------------------------------------ sky, moon, mountains
const skyU = { stops: { value: Array.from({ length: 5 }, () => new THREE.Vector4()) }, sunDir: U.sunDir, sunC: U.sunC, moonDir: { value: V([Math.cos(1.824) * .983, Math.sin(1.824) * .983, .184]).normalize() }, moon: { value: 1 }, disc: { value: 1 } };
const SKY = `uniform vec4 stops[5];uniform vec3 sunDir,sunC;
vec3 sky(vec3 d){float e=max(d.y,0.);vec3 c=stops[0].rgb;for(int i=1;i<5;i++)c=mix(c,stops[i].rgb,smoothstep(stops[i-1].w,stops[i].w,e));
 float s=max(dot(normalize(vec3(d.x,max(d.y,0.),d.z)),sunDir),0.);return c+sunC*(pow(s,6.)*.10+pow(s,60.)*.16);}`;
const dome = new THREE.Mesh(new THREE.SphereGeometry(3000, 48, 32), new THREE.ShaderMaterial({
  uniforms: { ...skyU, wave: { value: wave } }, side: THREE.BackSide, depthWrite: false, toneMapped: false,
  vertexShader: "varying vec3 d;void main(){d=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
  fragmentShader: `varying vec3 d;uniform vec3 moonDir;uniform float moon,disc;uniform sampler2D wave;${SKY}
void main(){vec3 n=normalize(d);vec3 c=sky(n);float a=acos(clamp(dot(n,moonDir),-1.,1.));
 vec3 r=normalize(cross(moonDir,vec3(0.,1.,0.))),u=cross(r,moonDir);vec2 q=vec2(dot(n,r),dot(n,u))/.036;
 float t=texture2D(wave,q*.11+.3).a;vec3 m=mix(vec3(1.05,.93,.74),vec3(.86,.68,.46),smoothstep(.45,.62,t));
 c=mix(c,m*max(moon,.001),disc*step(.01,moon)*smoothstep(.0366,.0354,a));c+=vec3(1.,.86,.62)*moon*disc*.10*exp(-max(a-.036,0.)*16.);
 gl_FragColor=vec4(c,1.);}` }));
dome.renderOrder = -10;
scene.add(dome);

const hills = new THREE.Group();
[[620, 62, 1], [900, 120, 2], [1300, 215, 3]].forEach(([r, h, s], k) => {
  const n = 2400, P = [], I = [];
  for (let i = 0; i < n; i++) {
    const a = (-12 + 384 * i / (n - 1)) * Math.PI / 180; let f = 0, A = 1, t = 0;
    for (let o = 0; o < 9; o++) { f += A * (noise2(a * 5 * 2 ** o + s * 17, s * 9, o + s * 7) * 2 - 1); t += A; A *= .52; }
    const north = Math.max(0, Math.sin(a)) ** .5;
    let z = Math.max(h * (f / t * 1.5 + .3) * (1 + .4 * Math.sin(a * 5 + s)) * (.35 + .65 * north), -2);
    if (k === 2) z = Math.max(z * .75, 262 * Math.max(0, 1 - Math.abs(a - 2.2078) / .3) ** 1.55);
    P.push(Math.cos(a) * r, -4, -Math.sin(a) * r, Math.cos(a) * r, z, -Math.sin(a) * r);
    if (i) { const b = i * 2; I.push(b - 2, b, b + 1, b - 2, b + 1, b - 1); }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(P, 3)); g.setIndex(I);
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ side: THREE.DoubleSide, uniforms: { rock: { value: new THREE.Color() }, snow: { value: new THREE.Color() }, haze: U.haze, wave: { value: wave }, h: { value: [62, 120, 240][k] } },
    vertexShader: "varying vec3 p;void main(){p=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
    fragmentShader: `varying vec3 p;uniform vec3 rock,snow,haze;uniform sampler2D wave;uniform float h;
void main(){float an=atan(p.z,p.x);float n=texture2D(wave,vec2(an*2.2,p.y/h*.12)).a,s=texture2D(wave,vec2(an*7.,p.y*.0009)).b;
 float f=smoothstep(0.,h*.85,p.y+(n-.5)*h*.6);vec3 c=rock;if(h>200.)c=mix(rock,snow,smoothstep(150.,176.,p.y+(s-.5)*230.));gl_FragColor=vec4(mix(haze,c,f),1.);}` }));
  m.renderOrder = -9 + (2 - k); hills.add(m);
});
scene.add(hills);

// ------------------------------------------------------------------ sea with a planar reflection
const mirror = new THREE.WebGLRenderTarget(16, 16, { type: THREE.HalfFloatType, samples: 2 });
const mirrorCam = new THREE.PerspectiveCamera(), texM = new THREE.Matrix4();
const seaU = { ...skyU, haze: U.haze, wave: { value: wave }, refl: { value: mirror.texture }, texM: { value: texM }, time: U.time, deep: { value: new THREE.Color() }, shal: { value: new THREE.Color() }, useRefl: { value: 1 }, amb: { value: 1 } };
const SEA_V = "varying vec3 w;varying vec4 t;uniform mat4 texM;void main(){vec4 q=modelMatrix*vec4(position,1.);w=q.xyz;t=texM*q;gl_Position=projectionMatrix*viewMatrix*q;}";
const SEA_F = sea => `varying vec3 w;varying vec4 t;uniform sampler2D wave,refl;uniform float time,useRefl,amb;uniform vec3 deep,shal,haze;${SKY}
void main(){vec3 V=cameraPosition-w;float D=length(V);V/=D;vec2 p=w.xz;
 vec4 a=texture2D(wave,p*.021+vec2(.006,.004)*time),b=texture2D(wave,p.yx*.067-vec2(.011,.007)*time),c=texture2D(wave,p*.19+vec2(-.02,.013)*time);
 vec2 s=((a.rg-.502)*1.0+(b.rg-.502)*.7+(c.rg-.502)*.35)*${sea ? "1.0" : ".30"};
 float R=pow(pow(abs(p.x)/37.,2.3)+pow(abs(p.y)/31.,2.3),1./2.3);
 ${sea ? "float ring=sin(R*95.-time*1.1+a.b*7.)*smoothstep(1.45,1.02,R)*.05;s+=normalize(p+.001)*ring;" : ""}
 s*=1./(1.+D*.0045);vec3 N=normalize(vec3(-s.x,1.,-s.y));
 float F=.025+.975*pow(1.-max(dot(N,V),0.),5.);
 vec3 r=reflect(-V,N);r.y=abs(r.y);vec3 env=sky(r);
 if(useRefl>.5){vec2 q=t.xy/t.w+s*vec2(.10,.16);float k=.006+.0001*D;env=texture2D(refl,q).rgb*.34+texture2D(refl,q+vec2(s.y*.05,k)).rgb*.24+texture2D(refl,q-vec2(s.x*.05,k)).rgb*.24+texture2D(refl,q+vec2(s.x*.09,k*2.3)).rgb*.18;}
 vec3 base=mix(deep,shal,${sea ? "smoothstep(1.24,.98,R+(a.b-.5)*.2)" : ".35"})*amb;
 vec3 col=mix(base,env,clamp(F*.92+.015,0.,.94));
 col+=sunC*pow(max(dot(reflect(-V,N),sunDir),0.),260.)*1.6;
 ${sea ? `float fo=smoothstep(.60,.72,c.b*.55+b.b*.45+.20*smoothstep(1.075,1.,R))*smoothstep(1.13,1.03,R);col=mix(col,vec3(.86,.9,.9)*(amb*.9+.05),fo*.8);
 col=mix(col,haze,smoothstep(110.,640.,length(p))*.97);` : ""}
 gl_FragColor=vec4(col,1.);}`;
const seaMat = new THREE.ShaderMaterial({ uniforms: seaU, vertexShader: SEA_V, fragmentShader: SEA_F(true) });
const sea = new THREE.Mesh(new THREE.CircleGeometry(2900, 96).rotateX(-Math.PI / 2), seaMat);
sea.renderOrder = -5;
scene.add(sea);
const pondMat = new THREE.ShaderMaterial({ uniforms: { ...seaU, useRefl: { value: 0 } }, vertexShader: SEA_V, fragmentShader: SEA_F(false), side: THREE.DoubleSide });

// ------------------------------------------------------------------ mist
const mist = new THREE.Group();
const mistMat = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { wave: { value: wave }, time: U.time, haze: U.haze, k: { value: .5 } },
  vertexShader: "varying vec3 w;void main(){vec4 q=modelMatrix*vec4(position,1.);w=q.xyz;gl_Position=projectionMatrix*viewMatrix*q;}",
  fragmentShader: `varying vec3 w;uniform sampler2D wave;uniform float time,k;uniform vec3 haze;
void main(){vec2 p=w.xz;float n=texture2D(wave,p*.0042+vec2(.0011,.0004)*time+w.y*.13).a*.65+texture2D(wave,p*.013-vec2(.0016,.0009)*time+w.y*.31).b*.35;
 float r=length(p*vec2(1.,1.15));float a=smoothstep(.46,.72,n)*smoothstep(38.,95.,r)*smoothstep(330.,170.,r);
 float g=abs(normalize(cameraPosition-w).y);a*=smoothstep(.0,.10,g)*smoothstep(45.,190.,length(cameraPosition-w));gl_FragColor=vec4(haze*1.02,a*k*.34);}` });
for (let i = 0; i < 6; i++) { const m = new THREE.Mesh(new THREE.RingGeometry(36, 330, 64, 1).rotateX(-Math.PI / 2), mistMat); m.position.y = .6 + i * 1.05; m.renderOrder = 5 + i; mist.add(m); }
scene.add(mist);

// ------------------------------------------------------------------ what falls: petals east, leaves west, snow north, fireflies south
function fall(n, c, size, box, speed, colors, kind) {
  const P = new Float32Array(n * 3), S = new Float32Array(n * 4), C = new Float32Array(n * 3), k = new THREE.Color();
  for (let i = 0; i < n; i++) { const q = V([c[0] + (Math.random() - .5) * box[0], c[1] + (Math.random() - .5) * box[1], 0]); P.set([q.x, 0, q.z], i * 3); S.set([Math.random(), Math.random(), Math.random(), .6 + Math.random() * .8], i * 4); k.set(colors[i % colors.length]); C.set([k.r, k.g, k.b], i * 3); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(P, 3)); g.setAttribute("s", new THREE.BufferAttribute(S, 4)); g.setAttribute("c", new THREE.BufferAttribute(C, 3));
  g.boundingSphere = new THREE.Sphere(V([c[0], c[1], 12]), 60);
  const m = new THREE.Points(g, new THREE.ShaderMaterial({ transparent: true, depthWrite: false, uniforms: { time: U.time, amb: seaU.amb, px: { value: 1 }, on: { value: 1 } },
    defines: { KIND: kind },
    vertexShader: `attribute vec4 s;attribute vec3 c;uniform float time,px;varying vec3 col;varying vec4 q;void main(){vec3 p=position;float H=${box[2].toFixed(1)};
 float y=mod(s.x*H-time*${speed.toFixed(2)}*s.w,H);p.y=y+${c[2].toFixed(1)};
 #if KIND==3
 p.y=${c[2].toFixed(1)}+s.x*H+sin(time*.4+s.y*40.)*.8;p.x+=sin(time*.31+s.z*50.)*2.2;p.z+=cos(time*.27+s.y*50.)*2.2;
 #else
 p.x+=sin(time*.7*s.w+s.y*40.)*1.1+(H-y)*.22;p.z+=cos(time*.6+s.z*40.)*.9;
 #endif
 q=s;col=c;vec4 m=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*m;gl_PointSize=${size.toFixed(2)}*s.w*px/-m.z;}`,
    fragmentShader: `uniform float time,amb,on;varying vec3 col;varying vec4 q;void main(){vec2 p=gl_PointCoord*2.-1.;float a;
 #if KIND==3
 float r=length(p);float b=pow(.5+.5*sin(time*1.7*q.w+q.y*60.),3.);gl_FragColor=vec4(col*5.*b,exp(-r*r*5.)*smoothstep(1.,.55,r)*on*b);
 #elif KIND==2
 a=smoothstep(1.,.2,length(p));gl_FragColor=vec4(col*amb*1.1,a*.85);
 #else
 float t=time*2.*q.w+q.z*30.;mat2 R=mat2(cos(t),-sin(t),sin(t),cos(t));p=R*p;p.y/=.25+.75*abs(cos(t*1.3));a=1.-smoothstep(.8,.95,length(p*vec2(1.5,1.)));if(a<.05)discard;gl_FragColor=vec4(col*amb*1.15,a);
 #endif
 }` }));
  m.renderOrder = 20; scene.add(m); return m;
}
const falling = [
  fall(420, [29, 2, 1], .13, [22, 46, 20], .55, ["#f7c3cf", "#fbe3e4", "#f2a9bb"], 1),
  fall(260, [-25, -8, 1], .17, [24, 36, 18], .7, ["#c5281a", "#e2661c", "#eba42c"], 1),
  fall(900, [-12, 20, 8], .11, [44, 26, 34], .8, ["#ffffff"], 2),
];
const flies = fall(70, [-3, -20, 3], .34, [38, 16, 6], 0, ["#d8ff7a", "#ffe27a"], 3);

// ------------------------------------------------------------------ temple material patch: baked lantern light
// polished metal mirrors the lamps instead of glowing evenly: two soft lamp shapes, seen in the reflection direction
const LAMPS_IN_METAL = `vec3 rr=inverseTransformDirection(reflect(-normalize(vViewPosition),normal),viewMatrix);
float ms=.10+.42*smoothstep(-.35,.95,rr.y)+2.1*pow(max(dot(rr,vec3(.0,.55,.835)),0.),9.)+1.1*pow(max(dot(rr,vec3(-.80,.22,.56)),0.),14.)+.8*pow(max(dot(rr,vec3(.86,.10,.50)),0.),18.);`;
function patch(m, inst) {
  const metal = m.name === "gold" || m.name === "bronze";
  m.onBeforeCompile = s => {
    s.uniforms.uLamp = U.lamp;
    s.vertexShader = s.vertexShader.replace("#include <common>", `#include <common>\nattribute vec4 ${inst ? "_shade" : "_lamp"};varying vec2 vL;`).replace("#include <begin_vertex>", `#include <begin_vertex>\nvL=${inst ? "vec2(_shade.y,_shade.x)" : "_lamp.xy"};`);
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec2 vL;uniform float uLamp;")
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>\n${metal ? LAMPS_IN_METAL : "float ms=1.;"}totalEmissiveRadiance+=ms*(diffuseColor.rgb+.012)*vec3(1.,.54,.22)*uLamp*(vL.x*1.6+vL.x*vL.x*1.1)${inst ? "*.5" : ""};`)
      // the baked occlusion sits in the colour; take most of it back out of direct sunlight, which has real shadows
      .replace("#include <lights_fragment_end>", `#include <lights_fragment_end>\nfloat ok=max(vL.y,.16);reflectedLight.directDiffuse*=${inst ? "mix(1.,1./ok,.35)*.74" : "mix(1.,1./ok,.75)"};reflectedLight.indirectSpecular*=ok;${metal ? "reflectedLight.directSpecular=min(reflectedLight.directSpecular,vec3(1.6,1.3,.8));" : ""}`);
  };
  m.customProgramCacheKey = () => inst ? "i" : metal ? "m" : "v";
}

// ------------------------------------------------------------------ light and mood
const pm = new THREE.PMREMGenerator(renderer), envScene = new THREE.Scene(), envDome = dome.clone();
envScene.add(envDome);
const envFloor = new THREE.Mesh(new THREE.CircleGeometry(2000, 32).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: "#222" }));
envFloor.position.y = -40; envScene.add(envFloor);
let env, mood = "dusk", dirty = true, glowMats = [];
function setMood(name) {
  mood = name;
  const k = MOODS[name], [el, az] = k.sun.map(v => v * Math.PI / 180);
  U.sunDir.value.set(Math.cos(az) * Math.cos(el), Math.sin(el), -Math.sin(az) * Math.cos(el));
  sun.position.copy(U.sunDir.value).multiplyScalar(210).add(new THREE.Vector3(0, 8, 4)); sun.target.position.set(0, 8, 4); sun.target.updateMatrixWorld();
  sun.color.set(k.sunC); sun.intensity = k.sunI; U.sunC.value.set(k.sunC).multiplyScalar(name === "night" ? .25 : 1);
  const st = k.sky; for (let i = 0; i < 5; i++) { const [c, p] = st[Math.min(i, st.length - 1)], q = new THREE.Color(c); skyU.stops.value[i].set(q.r, q.g, q.b, i < st.length ? p : p + i * .01); }
  U.haze.value.set(k.haze); skyU.moon.value = k.moon; seaU.deep.value.set(k.deep); seaU.shal.value.set(k.shal); seaU.amb.value = name === "night" ? .35 : name === "day" ? 1 : .8;
  hills.children.forEach((m, i) => { m.material.uniforms.rock.value.set(k.far[i]); m.material.uniforms.snow.value.set(k.snow); });
  U.lamp.value = k.lamp; fill.intensity = name === "night" ? .12 : .55; mistMat.uniforms.k.value = k.mist; flies.material.uniforms.on.value = k.fly; flies.visible = k.fly > 0;
  renderer.toneMappingExposure = k.exp;
  glowMats.forEach(m => m.emissiveIntensity = (m.name === "glowred" ? .10 + .05 * (name === "night") : 1) * k.glow);
  skyU.disc.value = 0; envFloor.material.color.set(k.deep); if (env) env.dispose(); env = pm.fromScene(envScene, .02, 1, 4000); skyU.disc.value = 1;
  scene.environment = env.texture; scene.environmentIntensity = k.env;
  renderer.shadowMap.needsUpdate = true; dirty = true;
  document.querySelectorAll("[data-mood]").forEach(b => b.setAttribute("aria-pressed", b.dataset.mood === name));
}
$("moods").addEventListener("click", e => { const m = e.target.dataset.mood; if (m) setMood(m); });

// ------------------------------------------------------------------ camera moves
let flight = null, room = 0, snap = true;
const fit = s => { const e = V(s.eye), t = V(s.at), w = innerWidth / innerHeight; if (w < 1.45) e.sub(t).multiplyScalar(Math.min(1 + (1.45 - w) * .75, 1.95)).add(t); return [e, t]; };
function go(i, now) {
  const s = STOPS[i], [e, t] = fit(s);
  caption(s);
  document.querySelectorAll("#stops button").forEach((b, j) => { b.setAttribute("aria-pressed", i === j); if (i === j && !now) b.scrollIntoView({ block: "nearest", inline: "center", behavior: still ? "auto" : "smooth" }); });
  if (now || still) { snap = true; setLens(s.fov || 32); camera.position.copy(e); controls.target.copy(t); controls.update(); flight = null; return; }
  // swing round the island instead of through it
  const a = new THREE.Spherical().setFromVector3(camera.position.clone().setY(0)), b = new THREE.Spherical().setFromVector3(e.clone().setY(0));
  let d = b.theta - a.theta; d -= Math.round(d / (2 * Math.PI)) * 2 * Math.PI;
  flight = { k: 0, l0: lens, l1: s.fov || 32, p0: camera.position.clone(), t0: controls.target.clone(), p1: e, t1: t, th: a.theta, d, r0: a.radius, r1: b.radius, lift: Math.abs(d) * 14, out: Math.abs(d) * 22, len: 1.8 + Math.abs(d) * .7 };
}
$("stops").addEventListener("click", e => { const i = e.target.dataset.i; if (i !== undefined) go(+i); });
controls.addEventListener("start", () => flight = null);
addEventListener("keydown", e => { if ($("dlg").open) { if (e.key === "ArrowRight") step(1); if (e.key === "ArrowLeft") step(-1); } });

// ------------------------------------------------------------------ frame
function setLens(v) { lens = v; camera.fov = W / H < .8 ? Math.min(v * 1.35, 62) : v; camera.updateProjectionMatrix(); const px = H * renderer.getPixelRatio() / Math.tan(camera.fov * Math.PI / 360) / 2; [...falling, flies].forEach(m => m.material.uniforms.px.value = px); }
let composer, bloom, quality = 2, W = 0, H = 0;
function resize() {
  W = innerWidth; H = innerHeight;
  const dpr = Math.min(devicePixelRatio, [.8, 1, 1.75][quality]);
  renderer.setPixelRatio(dpr); renderer.setSize(W, H, false);
  camera.aspect = W / H; setLens(lens);
  if (composer) composer.dispose();
  composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(W * dpr, H * dpr, { type: THREE.HalfFloatType, samples: quality ? 4 : 2 }));
  composer.setPixelRatio(dpr); composer.setSize(W, H);
  composer.addPass(new RenderPass(scene, camera));
  bloom = new UnrealBloomPass(new THREE.Vector2(W / 2, H / 2), .24, .6, 1.0); if (quality) composer.addPass(bloom);
  composer.addPass(new OutputPass());
  const s = Math.min(1, 1100 / (W * dpr)) * (quality === 2 ? 1 : .6); mirror.setSize(W * dpr * s | 0, H * dpr * s | 0);
  dirty = true;
}
addEventListener("resize", resize);
const clip = [new THREE.Plane(new THREE.Vector3(0, 1, 0), .02)], last = new THREE.Matrix4();
function reflect() {
  camera.updateMatrixWorld();
  if (!dirty && last.equals(camera.matrixWorld)) return;
  last.copy(camera.matrixWorld);
  const p = camera.position, d = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion), u = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
  mirrorCam.position.set(p.x, -p.y, p.z); mirrorCam.up.set(u.x, -u.y, u.z).negate().multiplyScalar(-1);
  mirrorCam.lookAt(p.x + d.x, -(p.y + d.y), p.z + d.z);
  mirrorCam.projectionMatrix.copy(camera.projectionMatrix); mirrorCam.projectionMatrixInverse.copy(camera.projectionMatrixInverse); mirrorCam.updateMatrixWorld();
  texM.set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1).multiply(mirrorCam.projectionMatrix).multiply(mirrorCam.matrixWorldInverse);
  const hide = [sea, mist, hills, flies, ...falling, ...(quality < 2 ? plants : [])], vis = hide.map(o => o.visible);
  hide.forEach(o => o.visible = false);
  const tm = renderer.toneMapping; renderer.toneMapping = THREE.NoToneMapping; renderer.clippingPlanes = clip;
  renderer.setRenderTarget(mirror); renderer.clear(); renderer.render(scene, mirrorCam); renderer.setRenderTarget(null);
  renderer.toneMapping = tm; renderer.clippingPlanes = []; hide.forEach((o, i) => o.visible = vis[i]);
}
const plants = [];
const clock = new THREE.Clock(); let slow = 0, seen = 0;
function frame() {
  const dt = Math.min(clock.getDelta(), .1);
  if (!still) U.time.value += dt;
  if (flight) {
    const f = flight; f.k = Math.min(1, f.k + dt / f.len); const k = f.k < .5 ? 4 * f.k ** 3 : 1 - (2 - 2 * f.k) ** 3 / 2, w = Math.sin(Math.PI * k);
    const r = f.r0 + (f.r1 - f.r0) * k + w * f.out, th = f.th + f.d * k;
    camera.position.set(Math.sin(th) * r, f.p0.y + (f.p1.y - f.p0.y) * k + w * f.lift, Math.cos(th) * r); controls.target.lerpVectors(f.t0, f.t1, k); setLens(f.l0 + (f.l1 - f.l0) * k);
    if (f.k === 1) flight = null;
  }
  controls.update(); if (camera.position.y < 1.4) camera.position.y = 1.4;
  if (seaU.useRefl.value) reflect();
  // open the exposure when the view faces into the light
  const cx = camera.position.x - controls.target.x, cz = camera.position.z - controls.target.z, sd = U.sunDir.value;
  const back = THREE.MathUtils.smoothstep(-(cx * sd.x + cz * sd.z) / (Math.hypot(cx, cz) * Math.hypot(sd.x, sd.z) + 1e-6), .15, .95);
  const p = camera.position, inside = Math.abs(p.x) < 9 && p.y > 9.5 && p.y < 16.5 && p.z < 6.5 && p.z > -8;       // eyes adjust inside the hall
  room += ((inside ? 1 : 0) - room) * (snap ? 1 : Math.min(1, dt * 2.5)); snap = false;
  renderer.toneMappingExposure = MOODS[mood].exp * (1 + back * MOODS[mood].back) * (1 - room * (1 - MOODS[mood].room));
  dirty = false; composer.render(dt);
  // step the quality down if this device can't keep up
  if (++seen > 40 && !document.hidden) { slow = slow * .95 + dt * .05; if (slow > .045 && quality > 0) { quality--; if (!quality) seaU.useRefl.value = 0; slow = 0; seen = 0; resize(); } }
}

// ------------------------------------------------------------------ load
// The model is one .glb, or base64 text in parts on hosts that only serve text (see site.mjs).
const unbase64 = t => { if (Uint8Array.fromBase64) return Uint8Array.fromBase64(t); const b = atob(t), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; };
const join = L => { const a = new Uint8Array(L.reduce((n, p) => n + p.length, 0)); let o = 0; for (const p of L) { a.set(p, o); o += p.length; } return a; };
async function fetchModel() {
  const meta = document.querySelector("meta[name=model]"), total = +meta.dataset.bytes; let n = 0;
  return join(await Promise.all(meta.content.split(" ").map(async url => {
    const r = await fetch(url); if (!r.ok) throw new Error(r.status + " " + url);
    const got = [], rd = r.body.getReader();
    for (;;) {
      const { done, value } = await rd.read(); if (done) break;
      got.push(value); n += value.length;
      $("msg").textContent = `Loading the model, ${(n / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`; $("bar").style.width = Math.min(98, 100 * n / total) + "%";
    }
    const all = join(got); return url.endsWith(".txt") ? unbase64(new TextDecoder().decode(all)) : all;
  }))).buffer;
}
try {
  const buf = await fetchModel();
  $("msg").textContent = "Preparing the scene";
  await MeshoptDecoder.ready;
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(buf, "");
  const seenM = new Set();
  gltf.scene.traverse(o => {
    if (!o.isMesh) return;
    const g = o.geometry, m = o.material, leaf = m.name === "leaf" && o.isInstancedMesh;
    if (m.name === "water") { o.material = pondMat; return; }
    if (m.map) m.map.anisotropy = 8;
    o.castShadow = !["glow", "glowred", "fall"].includes(m.name); o.receiveShadow = m.name !== "glow";
    if (leaf) {
      plants.push(o);
      const a = g.getAttribute("_SHADE"), A = new Uint8Array(a.count * 4);
      for (let i = 0; i < a.count; i++) A.set([a.getX(i) * 255, a.getY(i) * 255, a.getZ(i) * 255, 255], i * 4);
      g.deleteAttribute("_SHADE"); g.setAttribute("_shade", new THREE.InstancedBufferAttribute(A, 4, true));
      const pink = /sakura|petal/.test(o.name) ? [1.05, .90, .96] : [1, 1, 1], col = new Float32Array(a.count * 3), autumn = /maple|fallen/.test(o.name) ? .16 : .07;
      for (let i = 0; i < a.count; i++) { const s = a.getX(i), h = a.getZ(i) - .5, v = s * (1 + h * .35); col.set([v * (1 + h * autumn) * pink[0], v * (1 - h * autumn) * pink[1], v * pink[2]], i * 3); }
      o.instanceColor = new THREE.InstancedBufferAttribute(col, 3);
      o.material = m.clone(); o.material.name = "leafi"; o.material.shadowSide = THREE.DoubleSide; patch(o.material, true); o.computeBoundingSphere(); return;
    }
    if (seenM.has(m)) return; seenM.add(m);
    if (m.name === "glow" || m.name === "glowred") { glowMats.push(m); if (m.name === "glow") { m.vertexColors = false; m.color.set("#000"); } }
    if (m.name === "fall") { m.depthWrite = false; m.onBeforeCompile = s => { s.uniforms.time = U.time; s.uniforms.wv = { value: wave };
      s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute vec2 uv0f;varying vec2 fu;").replace("#include <begin_vertex>", "#include <begin_vertex>\nfu=(uv0f-.5)*64.;");
      s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec2 fu;uniform float time;uniform sampler2D wv;").replace("#include <color_fragment>", "float fl=texture2D(wv,vec2(fu.x*.10-time*.22,fu.y*.55)).b;diffuseColor.rgb=vec3(.86,.93,.95);diffuseColor.a=.25+.75*smoothstep(.36,.60,fl);"); };
      }
    if (["paint", "wood", "tile", "stone", "sand", "gold", "bronze"].includes(m.name)) patch(m, false);
  });
  gltf.scene.traverse(o => { if (o.isMesh && o.material.name === "fall" && o.geometry.attributes.uv) o.geometry.setAttribute("uv0f", o.geometry.attributes.uv); });
  scene.add(gltf.scene);
  setMood("dusk"); resize(); go(Math.max(0, STOPS.findIndex(s => "#" + s.id === location.hash)), true);
  frame();
  $("stage").classList.add("live"); document.body.classList.add("live");
  window.__ready = true; window.__view = { frame, go, setMood, camera, controls, renderer, scene, U, setQuality: q => { quality = q; resize(); } };
  renderer.setAnimationLoop(() => { if (!document.hidden && !$("dlg").open) frame(); else clock.getDelta(); });
} catch (e) {
  console.error(e);
  $("msg").textContent = "The live model didn't load. This is a still render; more are under Renders.";
  $("bar").parentElement.remove();
}
