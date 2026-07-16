import fs from 'fs';

const buffer = fs.readFileSync('public/rp_carla_rigged_001_yup_a.glb');
const jsonLength = buffer.readUInt32LE(12);
const jsonData = buffer.toString('utf8', 20, 20 + jsonLength);
const gltf = JSON.parse(jsonData);

console.log('=== MATERIALS ===');
gltf.materials?.forEach((m: any, i: number) => {
  console.log(`Material ${i}: ${m.name}`);
  console.log('  pbrMetallicRoughness:', JSON.stringify(m.pbrMetallicRoughness));
  console.log('  alphaMode:', m.alphaMode);
  console.log('  doubleSided:', m.doubleSided);
});

console.log('\n=== TEXTURES ===');
console.log('Count:', gltf.textures?.length ?? 0);
gltf.textures?.forEach((t: any, i: number) => {
  const img = gltf.images?.[t.source];
  console.log(`Texture ${i}: source=${t.source}, mimeType=${img?.mimeType}, uri=${img?.uri}`);
});

console.log('\n=== IMAGES ===');
gltf.images?.forEach((img: any, i: number) => {
  const hasBV = img.bufferView !== undefined;
  console.log(`Image ${i}: mimeType=${img.mimeType} bufferView=${img.bufferView} uri=${img.uri} (embedded=${hasBV})`);
});
