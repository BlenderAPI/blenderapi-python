"""CanIBlend cases from the verified migration corpus."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from blenderapi import lint_script
from blenderapi.cli import main
from blenderapi.lint import _data


LEGACY = {
    "camera_visibility": 'obj.cycles_visibility.camera = False',
    "cycles_integrator": 'scene.cycles.progressive = "BRANCHED_PATH"',
    "square_samples": 'scene.cycles.use_square_samples = True',
    "tile_x": 'scene.render.tile_x = 256',
    "tile_y": 'scene.render.tile_y = 256',
    "sobol": 'scene.cycles.sampling_pattern = "SOBOL"',
    "obj_import": 'result = bpy.ops.import_scene.obj(filepath=path)',
    "stl_import": 'result = bpy.ops.import_mesh.stl(filepath=path)',
    "ply_import": 'result = bpy.ops.import_mesh.ply(filepath=path)',
    "socket_subsurface": 'socket = bsdf.inputs["Subsurface"]',
    "socket_subsurface_color": 'socket = bsdf.inputs["Subsurface Color"]',
    "socket_specular": 'socket = bsdf.inputs["Specular"]',
    "socket_transmission": 'socket = bsdf.inputs["Transmission"]',
    "socket_clearcoat": 'socket = bsdf.inputs["Clearcoat"]',
    "socket_clearcoat_roughness": 'socket = bsdf.inputs["Clearcoat Roughness"]',
    "socket_clearcoat_normal": 'socket = bsdf.inputs["Clearcoat Normal"]',
    "socket_sheen": 'socket = bsdf.inputs["Sheen"]',
    "socket_emission": 'socket = bsdf.inputs["Emission"]',
    "group_inputs": 'socket = group.inputs.new("NodeSocketFloat", "Gain")',
    "group_outputs": 'socket = group.outputs.new("NodeSocketFloat", "Gain")',
    "view_default": 'matches = scene.view_settings.view_transform == "Filmic"',
    "auto_smooth": 'mesh.use_auto_smooth = True',
    "smooth_angle": 'mesh.auto_smooth_angle = 0.523599',
    "split_normals": 'mesh.calc_normals_split()',
    "eevee_next": 'scene.render.engine = "BLENDER_EEVEE_NEXT"',
    "compositor": 'tree = scene.node_tree',
    "exr_b44": 'fmt.color_depth = "32"\nfmt.exr_codec = "B44"',
    "exr_depth_switch": 'fmt.color_depth = "16"\nfmt.exr_codec = "B44"\nfmt.color_depth = "32"',
}


class LintTests(unittest.TestCase):
    def test_all_migrations(self):
        rules = _data()["rules"]
        self.assertEqual(len(rules), 28)
        self.assertEqual(LEGACY.keys(), rules.keys())
        for key, source in LEGACY.items():
            with self.subTest(rule=key):
                report = lint_script(source)
                self.assertFalse(report["ok"])
                hit, = report["findings"]
                self.assertEqual(hit["rule"], key)
                self.assertEqual(hit["severity"], rules[key]["severity"])
                self.assertEqual(lint_script(hit["replacement"])["findings"], [])
                if key == "square_samples":
                    source = "scene.cycles.samples = 8\n" + source
                fixed = lint_script(source, fix=True)
                self.assertTrue(fixed["ok"], fixed)
                self.assertIn(hit["replacement"], fixed["fixed"])
                self.assertEqual(lint_script(fixed["fixed"], fix=True), fixed)

    def test_all_translated_labels_and_stable_types(self):
        names = _data()["nodeTypes"]
        self.assertEqual(len(names), 543)
        for name, types in names.items():
            with self.subTest(label=name):
                source = f"x = nodes[{name!r}]"
                warning = lint_script(source)
                self.assertTrue(warning["ok"])
                self.assertNotIn("fixed", warning)
                hit, = warning["findings"]
                self.assertEqual((hit["name"], hit["line"], hit["column"]), (name, 1, 5))
                self.assertFalse(lint_script(source, strict_locale=True)["ok"])
                result = lint_script(source, fix=True, strict_locale=True)
                self.assertTrue(result["ok"])
                self.assertEqual(result["findings"], [])
                self.assertTrue(result["fixed"].startswith("x = next(n for n in nodes if n.type "))
                for kind in [types] if isinstance(types, str) else types:
                    self.assertIn(json.dumps(kind), result["fixed"])
                    self.assertEqual(lint_script(f'node.type == "{kind}"')["findings"], [])

    def test_aliases_nested_fallback_and_sockets(self):
        source = '''from bpy import ops as op
op.import_mesh.stl(filepath="my.stl")
group = mat.node_tree.nodes
shader = group["Principled BSDF"]
shader.inputs["Clearcoat"].default_value = 0.5
out = group.get("Material Output", group["Emission"])'''
        self.assertEqual([(f["rule"], f["line"]) for f in lint_script(source)["findings"]], [
            ("stl_import", 2), ("node_name", 4), ("socket_clearcoat", 5), ("node_name", 6), ("node_name", 6)])
        fixed = lint_script(source, fix=True, strict_locale=True)
        self.assertEqual(fixed["findings"], [])
        self.assertIn('op.wm.stl_import(filepath="my.stl")', fixed["fixed"])
        self.assertIn('shader.inputs["Coat Weight"]', fixed["fixed"])
        self.assertIn('next((n for n in group if n.type == "OUTPUT_MATERIAL"), '
                      'next(n for n in group if n.type == "EMISSION"))', fixed["fixed"])
        self.assertEqual(lint_script('nodes.get("Math")', fix=True)["fixed"],
                         'next((n for n in nodes if n.type == "MATH"), None)')

    def test_ignore_renamed_keys_comments_and_unrelated_collections(self):
        source = '''if node.type == "BSDF_PRINCIPLED":
    print(next(n for n in nodes if n.type == "OUTPUT_MATERIAL"))
node.name = "Math"
nodes["Math"]
nodes["Custom"]
nodes.new("ShaderNodeMath")
other["Principled BSDF"]
node.inputs["Normal"]
# nodes["Emission"]
text = """mesh.use_auto_smooth = True
nodes["Emission"]"""
nodes = {}
x = nodes["Emission"]'''
        result = lint_script(source, fix=True, strict_locale=True)
        self.assertEqual(result["fixed"], source)
        self.assertEqual(result["findings"], [])

    def test_manual(self):
        for source in ('nodes["Math.001"]', 'try: nodes["Math"]\nexcept KeyError: pass',
                       'nodes["Math"] = custom', 'del nodes["Math"]', 'mesh.use_auto_smooth = False',
                       'scene.cycles.use_square_samples = True', 'scene.render.tile_x = 32\nscene.render.tile_y = 64'):
            result = lint_script(source, strict_locale=True, fix=True)
            self.assertFalse(result["ok"], source)
            self.assertTrue(all(f["manual"] for f in result["findings"]))
            self.assertEqual(result["fixed"], source)

    def test_pairing_and_scope(self):
        source = '''def setup(m: bpy.types.Mesh):
    m.use_auto_smooth = True
    m.auto_smooth_angle = 0.9
    scene.render.tile_x = 64
    scene.render.tile_y = 64
'''
        result = lint_script(source, fix=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["fixed"].count("tile_size = 64"), 1)
        self.assertEqual(result["fixed"].count("set_sharp_from_angle(angle=0.9)"), 1)

    def test_locations_and_privacy(self):
        source = '色 = nodes.get("Emission", "private-fallback")'
        hit, = lint_script(source)["findings"]
        self.assertEqual(hit["column"], 5)
        self.assertNotIn("private", json.dumps(hit))
        self.assertIn('"private-fallback"', lint_script(source, fix=True)["fixed"])
        self.assertEqual(lint_script('bsdf.inputs.get("Specular")')["findings"][0]["severity"],
                         "silent_wrong_output")

    def test_cli_fix_and_parse_error(self):
        def run(*flags):
            with redirect_stdout(StringIO()) as output:
                code = main(["lint", str(path), "--json", *flags])
            self.assertNotIn("private", output.getvalue())
            return code, json.loads(output.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private.py"
            original = '\ufeff# private\r\nx = nodes["Principled BSDF"]\r\n'.encode()
            path.write_bytes(original)
            self.assertEqual(run()[0], 0)
            self.assertEqual(run("--strict")[0], 1)
            self.assertEqual(path.read_bytes(), original)
            code, result = run("--fix", "--strict")
            self.assertEqual(code, 0)
            self.assertTrue(result["changed"])
            self.assertEqual(path.read_bytes(), '\ufeff# private\r\nx = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")\r\n'.encode())
            self.assertFalse(run("--fix")[1]["changed"])
            for raw in (b"nodes[", b"\xff"):
                path.write_bytes(raw)
                self.assertEqual(run("--fix")[0], 2)
                self.assertEqual(path.read_bytes(), raw)
