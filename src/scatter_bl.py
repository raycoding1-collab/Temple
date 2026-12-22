"""Turn recorded plant points into geometry-node instances."""
import bpy
import numpy as np
from meshkit import to_mesh, norm


def frames(D, seed=0):
    """Random roll about each direction; returns rotation matrices with local Z = D."""
    rg = np.random.default_rng(seed)
    z = norm(D)
    x = norm(np.cross(z, rg.normal(size=z.shape)))
    y = np.cross(z, x)
    return np.stack([x, y, z], -1)


def euler(R):
    """XYZ Euler angles from matrices."""
    sy = np.hypot(R[:, 0, 0], R[:, 1, 0])
    return np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), np.arctan2(-R[:, 2, 0], sy), np.arctan2(R[:, 1, 0], R[:, 0, 0])], 1)


def group(name, proto):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    ob = N("GeometryNodeObjectInfo")
    ob.inputs["Object"].default_value = proto
    ob.inputs["As Instance"].default_value = True
    ra, sa = N("GeometryNodeInputNamedAttribute"), N("GeometryNodeInputNamedAttribute")
    ra.data_type, sa.data_type = "FLOAT_VECTOR", "FLOAT"
    ra.inputs[0].default_value, sa.inputs[0].default_value = "rot", "scl"
    e2r = N("FunctionNodeEulerToRotation")
    iop = N("GeometryNodeInstanceOnPoints")
    L(gi.outputs[0], iop.inputs["Points"])
    L(ob.outputs["Geometry"], iop.inputs["Instance"])
    L(ra.outputs[0], e2r.inputs[0])
    L(e2r.outputs[0], iop.inputs["Rotation"])
    L(sa.outputs[0], iop.inputs["Scale"])
    L(iop.outputs[0], go.inputs[0])
    return ng


def build(points, protos, get_mat, coll, pcoll):
    n = 0
    for name, parts in points.items():
        P = np.concatenate([p[0] for p in parts])
        D = np.concatenate([p[1] for p in parts])
        s = np.concatenate([p[2] for p in parts])
        pr = bpy.data.objects.new("proto_" + name, to_mesh(protos[name], "proto_" + name, get_mat))
        pcoll.objects.link(pr)
        me = bpy.data.meshes.new("pts_" + name)
        me.vertices.add(len(P))
        me.vertices.foreach_set("co", P.astype(np.float32).ravel())
        a = me.attributes.new("rot", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", euler(frames(D, n)).astype(np.float32).ravel())
        a = me.attributes.new("scl", "FLOAT", "POINT")
        a.data.foreach_set("value", s.astype(np.float32))
        ob = bpy.data.objects.new("plants_" + name, me)
        coll.objects.link(ob)
        md = ob.modifiers.new("instances", "NODES")
        md.node_group = group("scatter_" + name, pr)
        n += len(P)
    return n
