"""Independent reader for the generated plate fixture. Only Pillow is extra."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys

from PIL import Image


def read(path):
    buf = path.read_bytes()
    assert struct.unpack_from("<4sII", buf) == (b"glTF", 2, len(buf))
    size, kind = struct.unpack_from("<I4s", buf, 12)
    assert kind == b"JSON"
    doc = json.loads(buf[20:20+size])
    count, kind = struct.unpack_from("<I4s", buf, 20+size)
    binary = buf[28+size:]
    assert kind == b"BIN\0" and count == len(binary)

    def chunk(index):
        view = doc["bufferViews"][index]
        assert view["buffer"] == 0 and "byteStride" not in view
        offset = view.get("byteOffset", 0)
        end = offset + view["byteLength"]
        assert 0 <= offset < end <= len(binary)
        return binary[offset:end]

    def values(index, kind, component, fmt, count):
        a = doc["accessors"][index]
        assert (a["type"], a["componentType"], a["count"]) == (kind, component, count)
        assert "sparse" not in a and not a.get("normalized", False)
        offset = a.get("byteOffset", 0)
        payload = chunk(a["bufferView"])
        assert offset + count*struct.calcsize(fmt) == len(payload)
        return list(struct.iter_unpack(fmt, payload[offset:]))

    (node,) = doc["nodes"]
    assert node["mesh"] == 0 and not {"matrix", "translation", "rotation", "scale"}.intersection(node)
    (mesh,) = doc["meshes"]
    (p,) = mesh["primitives"]
    assert p.get("mode", 4) == 4
    attr = p["attributes"]
    assert "COLOR_0" not in attr
    positions = values(attr["POSITION"], "VEC3", 5126, "<3f", 4)
    uvs = values(attr["TEXCOORD_0"], "VEC2", 5126, "<2f", 4)
    indices = [i for (i,) in values(p["indices"], "SCALAR", 5123, "<H", 6)]
    ids = []
    for (x, y, z), (u, v) in zip(positions, uvs):
        assert y == 0 and x in (0, 1) and z in (-1, 0)
        assert abs(129*u - (4 + 121*x)) < 1e-5
        assert abs(129*v - (125 + 121*z)) < 1e-5
        ids.append([(0,0), (1,0), (1,-1), (0,-1)].index((x,z)))
    faces = [tuple(ids[j] for j in indices[i:i+3]) for i in (0,3)]
    assert {min(t[i:]+t[:i] for i in range(3)) for t in faces} == {(0,1,2),(0,2,3)}

    pbr = doc["materials"][p["material"]]["pbrMetallicRoughness"]
    assert pbr.get("baseColorFactor", [1]*4) == [1]*4
    tex = pbr["baseColorTexture"]
    assert tex.get("texCoord", 0) == 0 and not tex.get("extensions")
    image = doc["images"][doc["textures"][tex["index"]]["source"]]
    assert image["mimeType"] == "image/png" and "uri" not in image
    with Image.open(io.BytesIO(chunk(image["bufferView"]))) as im:
        assert im.size == (129,129) and im.format == "PNG"
        rgb = im.convert("RGB")
        assert rgb.getpixel((64,64)) == (188,188,188)
        assert rgb.getpixel((10,10)) == (255,0,0)
        assert rgb.getpixel((118,118)) == (0,255,0)
        return hashlib.sha256(rgb.tobytes()).hexdigest()


def main(folder):
    observations = json.loads((folder / "observations.json").read_text(encoding="utf-8"))
    digest = read(folder / "plate.glb")
    assert digest == observations["rgb_sha256_top_first"]
    print("2 triangles, original UVs, neutral material, no COLOR_0, all 16,641 texels agree")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
