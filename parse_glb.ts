import fs from 'fs';
import { parse } from 'path';

// This is a naive glb parser just to get node names
const buffer = fs.readFileSync('public/rp_carla_rigged_001_yup_a.glb');

// The glb format: 
// 12 bytes header (magic, version, length)
// chunk 0: JSON (length, type, data)
const jsonLength = buffer.readUInt32LE(12);
const jsonType = buffer.readUInt32LE(16);
if (jsonType === 0x4E4F534A) { // 'JSON'
    const jsonData = buffer.toString('utf8', 20, 20 + jsonLength);
    const gltf = JSON.parse(jsonData);
    
    console.log("Nodes:");
    gltf.nodes.forEach((n: any, i: number) => {
        if (n.name && (n.name.toLowerCase().includes('hand') || n.name.toLowerCase().includes('finger') || n.name.toLowerCase().includes('index') || n.name.toLowerCase().includes('thumb'))) {
            console.log(`Node ${i}: ${n.name}`);
        }
    });
    
    console.log("\nMaterials:");
    if (gltf.materials) {
        gltf.materials.forEach((m: any, i: number) => {
            console.log(`Material ${i}: ${m.name}`);
        });
    }
}
