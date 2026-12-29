"""Generate a synthetic two-material hinge with single-precision UV inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def swatch_hash(palette):
    # Original 512x512 RGBA checker. The third color draws the grid.
    colors = [bytes.fromhex(color + "ff") for color in palette]
    digest = hashlib.sha256()
    for y in range(512):
        for x in range(512):
            index = 2 if min(x % 42, y % 42) < 2 else (x // 42 + y // 42) % 2
            digest.update(colors[index])
    return digest.hexdigest()


def generate(profile):
    path = Path(__file__).with_name("decimate-attributes.json")
    request = json.loads(path.read_bytes())
    layers = request["attributes"]
    skin = layers["skin"]
    surface = layers["surface"]
    request.update(target_faces=100, max_collapses=30, face_materials={})
    obj = request["object"]
    obj.update(vertices=[], faces=[])
    surface["faces"] = {}
    textures = surface["textures"]
    textures["plate"][0]["sha256"] = swatch_hash(["28a3ce", "43caea", "296b9c"])
    textures["inlay"] = [dict(id="brass", uv_set="UVMap",
                              sha256=swatch_hash(["f19642", "f2c557", "ab662e"]))]
    keys = [[1, 0, 0], [41, 0, 0.57], [81, -0.45, 0], [121, 0, 0]]
    motion = json.dumps(keys, separators=(",", ":")).encode()
    skin.update(clips={"fold": hashlib.sha256(motion).hexdigest()},
                weights={}, locked_vertices=["v14"], max_deviation_m=0.015)
    skin["joints"][0]["bind"][1][3] = -0.5
    skin["joints"][0]["inverse_bind"][1][3] = 0.5
    for pose in skin["poses"]:
        pose["joint_world"][0][1][3] = -0.5

    for y in range(7):
        for x in range(13):
            point = 13 * y + x
            name = "v" + str(point)
            position = [(x - 6) * 0.25, (y - 3) * 0.25, 0]
            weight = min(1, max(0, position[0] * 2 + 0.5))
            obj["vertices"].append(dict(id=name, position=position))
            skin["weights"][name] = [1 - weight, weight]
            if x == 0 or y == 0:
                continue
            mirrored = x > 6
            for tri in [[point - 14, point - 13, point], [point - 14, point, point - 1]]:
                face = "t" + str(len(obj["faces"]))
                obj["faces"].append(dict(id=face, vertices=tri))
                request["face_materials"][face] = "inlay" if mirrored else "plate"
                corners = []
                for index in tri:
                    u, v = (index % 13) / 12.0, (index // 13) / 6.0
                    uv = [[f32(1 - u if mirrored else u), f32(v)],
                          [f32(u * 0.75 + 0.125), f32(v * 0.75 + 0.125)]]
                    sign = -1 if mirrored else 1
                    corners.append(dict(uv=uv, normal=[0, 0, 1], tangent=[sign, 0, 0, sign]))
                surface["faces"][face] = dict(charts=["rib" if mirrored else "main", "light"],
                                              corners=corners)
    if profile == "geometry":
        del request["attributes"]
    elif profile != "both":
        del layers["skin" if profile == "surface" else "surface"]
    return request


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["geometry", "surface", "skin", "both"])
    args = parser.parse_args()
    print(json.dumps(generate(args.profile), separators=(",", ":")))
