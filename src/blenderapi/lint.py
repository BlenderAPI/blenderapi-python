"""Static CanIBlend checks. Parse Python source without importing or executing it."""
import ast
from functools import cache
import json
from pathlib import Path
import re


@cache
def _data():
    # Snapshot of the CLI's verified migration and translated-name tables.
    return json.loads(Path(__file__).with_name("caniblend.json").read_bytes())


SOCKETS = {
    "Subsurface": "Subsurface Weight",
    "Subsurface Color": "Base Color",
    "Specular": "Specular IOR Level",
    "Transmission": "Transmission Weight",
    "Clearcoat": "Coat Weight",
    "Clearcoat Roughness": "Coat Roughness",
    "Clearcoat Normal": "Coat Normal",
    "Sheen": "Sheen Weight",
    "Emission": "Emission Color",
}
IMPORTS = {"obj": "import_scene.obj", "stl": "import_mesh.stl", "ply": "import_mesh.ply"}
OPS = {"bpy.ops." + op: ext for ext, op in IMPORTS.items()}
HINTS = {"context": "bpy.context", "scene": "scene", "scn": "scene", "bsdf": "principled", "principled": "principled",
         "mesh": "mesh", "obj": "object", "group": "group", "fmt": "format",
         "render": "scene.render", "cycles": "scene.cycles", "image_settings": "format"}
TYPES = {"Scene": "scene", "Mesh": "mesh", "Object": "object",
         "ShaderNodeBsdfPrincipled": "principled", "ImageFormatSettings": "format",
         "ShaderNodeTree": "group", "GeometryNodeTree": "group", "NodeTree": "group"}
MEMBERS = {
    "object.cycles_visibility": "camera_visibility",
    "scene.cycles.progressive": "cycles_integrator",
    "scene.cycles.use_square_samples": "square_samples",
    "scene.render.tile_x": "tile_x", "scene.render.tile_y": "tile_y",
    "scene.node_tree": "compositor", "mesh.use_auto_smooth": "auto_smooth",
    "mesh.auto_smooth_angle": "smooth_angle", "mesh.calc_normals_split": "split_normals",
    "group.inputs": "group_inputs", "group.outputs": "group_outputs",
}
ENUMS = {
    ("scene.render.engine", "BLENDER_EEVEE_NEXT"): ("eevee_next", "BLENDER_EEVEE"),
    ("scene.cycles.sampling_pattern", "SOBOL"): ("sobol", "TABULATED_SOBOL"),
}


class Inspector(ast.NodeVisitor):
    def __init__(self, source, tree):
        self.source = source
        self.aliases = {}
        self.constants = {}
        self.formats = {}
        self.owners = {}
        self.explicit_views = set()
        self.findings = []
        self.edits = []
        self.renamed = set()
        self.pending = []
        self.samples = {}
        self.parents = {}
        self.blocks = {}
        self.codec_values = {}
        self.raw = source.encode()
        self.starts = [0] + [m.end() for m in re.finditer(rb"\r\n?|\n", self.raw)]
        self.catches = False
        self.has_normals = False
        for parent in ast.walk(tree):
            if isinstance(parent, ast.ExceptHandler) and parent.type:
                self.catches |= any(isinstance(n, ast.Name) and n.id == "KeyError" for n in ast.walk(parent.type))
            if isinstance(parent, ast.Name) and parent.id == "normals":
                self.has_normals = True
            for child in ast.iter_child_nodes(parent):
                self.parents[child] = parent
            for _, block in ast.iter_fields(parent):
                if isinstance(block, list):
                    for stmt in block:
                        if isinstance(stmt, ast.stmt):
                            self.blocks[stmt] = id(block)

    def literal(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return self.constants.get(node.id)
        return None

    def resolve(self, node):
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, HINTS.get(node.id, node.id))
        if isinstance(node, ast.Attribute):
            path = self.resolve(node.value) + "." + node.attr
            return {"bpy.context.scene": "scene", "bpy.context.object": "object",
                    "bpy.context.active_object": "object", "object.data": "mesh",
                    "scene.render.image_settings": "format"}.get(path, path)
        if isinstance(node, (ast.Call, ast.Subscript)):
            if isinstance(node, ast.Subscript):
                owner, key = self.resolve(node.value), self.literal(node.slice)
            else:
                path = self.resolve(node.func)
                owner = path.removesuffix(".get").removesuffix(".new")
                arg = node.args[0] if node.args else next(
                    (k.value for k in node.keywords if k.arg in ("type", "name")), None)
                # Keep socket checks working after applying a locale repair.
                if path == "next" and isinstance(arg, ast.GeneratorExp) and len(arg.generators) == 1:
                    comp = arg.generators[0]
                    if isinstance(arg.elt, ast.Name) and isinstance(comp.target, ast.Name) and arg.elt.id == comp.target.id:
                        for test in comp.ifs:
                            if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                                    and ast.unparse(test.left) == arg.elt.id + ".type"
                                    and self.literal(test.comparators[0]) == "BSDF_PRINCIPLED"):
                                return "principled"
                key = self.literal(arg)
            if owner.endswith(".nodes") or owner == "nodes":
                return "principled" if key in ("Principled BSDF", "ShaderNodeBsdfPrincipled") else "node"
            return {"bpy.data.meshes": "mesh", "bpy.data.objects": "object",
                    "bpy.data.scenes": "scene", "bpy.data.node_groups": "group"}.get(owner, "?")
        return "?"

    def owner(self, node):
        # Track independent scenes and aliases of the same format settings.
        if isinstance(node, ast.Name):
            return self.owners.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return self.owner(node.value) + "." + node.attr
        return ast.unparse(node)

    def span(self, node):
        return (self.starts[node.lineno - 1] + node.col_offset,
                self.starts[node.end_lineno - 1] + node.end_col_offset)

    def text(self, node):
        start, end = self.span(node)
        return self.raw[start:end].decode()

    def report(self, key, node, edit=None, severity=None, **details):
        column = len(self.raw[self.starts[node.lineno-1]:self.span(node)[0]].decode()) + 1
        item = dict(rule=key, line=node.lineno, column=column, manual=True, **_data()["rules"].get(key, {}))
        if severity:
            item["severity"] = severity
        if edit is not None:
            self.edit(item, node, edit)
        self.findings.append(item)
        if details:
            self.pending.append((item, node, details))
        return item

    def edit(self, item, node, text):
        start, end = self.span(node)
        self.edits.append((start, end, text.encode()))
        item["manual"] = False

    def visit_Import(self, node):
        for name in node.names:
            self.aliases[name.asname or name.name.split(".")[0]] = name.name if name.asname else name.name.split(".")[0]

    def visit_ImportFrom(self, node):
        for name in node.names:
            self.aliases[name.asname or name.name] = f"{node.module}.{name.name}"

    def visit_FunctionDef(self, node):
        saved = self.aliases, self.constants, self.formats, self.owners, self.explicit_views
        saved_codecs, self.codec_values = self.codec_values, {}
        self.aliases, self.constants = self.aliases.copy(), self.constants.copy()
        self.formats, self.owners, self.explicit_views = {}, self.owners.copy(), set()
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            self.constants.pop(arg.arg, None)
            self.owners.pop(arg.arg, None)
            if arg.annotation:
                self.aliases[arg.arg] = TYPES.get(self.resolve(arg.annotation).split(".")[-1], "?")
            else:
                self.aliases[arg.arg] = HINTS.get(arg.arg, "?nodes" if arg.arg == "nodes" else "?")
        self.generic_visit(node)
        self.aliases, self.constants, self.formats, self.owners, self.explicit_views = saved
        self.codec_values = saved_codecs

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node):
        self.visit(node.value)
        value = self.literal(node.value)
        resolved = self.resolve(node.value)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            self.visit(target)
            if isinstance(target, ast.Name):
                self.aliases[target.id] = resolved
                self.constants[target.id] = value
                self.owners[target.id] = self.owner(node.value)
                continue
            if isinstance(target, ast.Attribute) and target.attr == "name" and value is not None:
                self.renamed.add(value)
            path = self.resolve(target)
            if (path, value) in ENUMS:
                key, new = ENUMS[path, value]
                self.report(key, node.value, json.dumps(new))
            if path == "scene.cycles.samples":
                self.samples.setdefault((self.blocks[node], self.owner(target.value)), []).append(node)
            if path == "scene.view_settings.view_transform":
                self.explicit_views.add(self.owner(target))
            if path in ("format.color_depth", "format.exr_codec"):
                owner = self.owner(target.value)
                depth, codec = self.formats.get(owner, (None, None))
                if path.endswith(".color_depth"):
                    if value == "32" and codec in ("B44", "B44A"):
                        self.report("exr_depth_switch", node.value, codec=self.codec_values[owner], stmt=node)
                    depth = value
                else:
                    if value in ("B44", "B44A") and depth == "32":
                        self.report("exr_b44", node.value, '"ZIP"')
                    codec = value
                    self.codec_values[owner] = node
                self.formats[owner] = depth, codec

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit_Assign(node)
        elif isinstance(node.target, ast.Name):
            self.aliases[node.target.id] = TYPES.get(self.resolve(node.annotation).split(".")[-1], "?")

    def visit_Attribute(self, node):
        path = self.resolve(node)
        if path in MEMBERS:
            key = MEMBERS[path]
            edit = None
            if key == "compositor":
                edit = ast.unparse(node.value) + ".compositing_node_group"
            self.report(key, node, edit, owner=self.owner(node.value))
        self.generic_visit(node)

    def socket(self, owner, key, optional=False):
        old = self.literal(key)
        if self.resolve(owner) == "principled.inputs" and old in SOCKETS:
            self.report("socket_" + old.lower().replace(" ", "_"), key, json.dumps(SOCKETS[old]),
                        "silent_wrong_output" if optional else "crash")

    def lookup(self, node, holder, key):
        name = self.literal(key)
        path = self.resolve(holder)
        if name and (path in ("nodes", "?nodes") or path.endswith(".nodes")):
            plain = re.sub(r"\.[0-9]{3}$", "", name)
            kinds = _data()["nodeTypes"].get(plain)
            if kinds:
                self.report("node_name", node, severity="other_language", holder=holder, name=name,
                            kinds=kinds if isinstance(kinds, list) else [kinds], numbered=plain != name)

    def visit_Subscript(self, node):
        self.lookup(node, node.value, node.slice)
        self.socket(node.value, node.slice)
        self.generic_visit(node)

    def visit_Call(self, node):
        path = self.resolve(node.func)
        if path in OPS:
            ext = OPS[path]
            # Preserve the local spelling of bpy.ops and all call arguments.
            prefix = node.func
            while isinstance(prefix, ast.Attribute) and self.resolve(prefix) != "bpy.ops":
                prefix = prefix.value
            edit = ast.unparse(prefix) + ".wm." + ext + "_import" if self.resolve(prefix) == "bpy.ops" else None
            self.report(ext + "_import", node.func, edit)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            self.socket(node.func.value, node.args[0], optional=True)
            self.lookup(node, node.func.value, node.args[0])
        self.generic_visit(node)

    def visit_Compare(self, node):
        if (len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)
                and self.resolve(node.left) == "scene.view_settings.view_transform"
                and self.owner(node.left) not in self.explicit_views
                and self.literal(node.comparators[0]) == "Filmic"):
            self.report("view_default", node.comparators[0], '"AgX"')
        self.generic_visit(node)

    def locale(self, item, node, info):
        holder, name = info["holder"], info["name"]
        optional = isinstance(node, ast.Call)
        item.update(name=name, note="Translated node names can make get() return its fallback." if optional
                    else "A translated node name can raise KeyError.",
                    replacement="Review the intended node type and missing-key handling.")
        if (info["numbered"] or self.catches or self.text(node).startswith("(")
                or (optional and (node.keywords or len(node.args) > 2 or any(isinstance(a, ast.Starred) for a in node.args)))
                or (not optional and not isinstance(node.ctx, ast.Load))):
            return
        kinds = [json.dumps(k) for k in info["kinds"]]
        test = "== " + kinds[0] if len(kinds) == 1 else "in {" + ", ".join(kinds) + "}"
        # Preserve edits inside the collection and optional fallback.
        start, end = self.span(node)
        left, right = self.span(holder)
        if start != left:
            return
        prefix = "next((n for n in " if optional else "next(n for n in "
        suffix = f" if n.type {test})"
        fallback = node.args[1] if optional and len(node.args) == 2 else None
        if fallback:
            end = self.span(fallback)[0]
            if self.raw[self.span(fallback)[1]:self.span(node)[1]].strip() not in (b")", b",)"):
                return
            suffix += ", "
        elif optional:
            suffix += ", None)"
        if b"#" in self.raw[right:end]:
            return
        self.edits.extend([(start, start, prefix.encode()), (right, end, suffix.encode())])
        item["manual"] = False
        # Avoid echoing arbitrary strings or paths in diagnostics.
        collection = self.text(holder)
        if not re.fullmatch(r"\w+(?:\.\w+)*", collection):
            collection = "nodes"
        item["replacement"] = prefix + collection + suffix + ("fallback)" if fallback else "")

    def group_socket(self, item, node, holder):
        method = self.parents[node]
        call = self.parents.get(method)
        if not (isinstance(method, ast.Attribute) and method.attr == "new" and isinstance(call, ast.Call)
                and call.func is method and len(call.args) + len(call.keywords) == 2):
            return
        args = dict(zip(("type", "name"), call.args))
        args.update((kw.arg, kw.value) for kw in call.keywords)
        kind = args.get("type")
        if (isinstance(kind, ast.Constant) and isinstance(kind.value, str)
                and re.fullmatch(r"NodeSocket(Float|Int|Bool|Vector|Color|Shader|String)", kind.value)
                and "name" in args and not isinstance(args["name"], ast.Starred)):
            direction = "INPUT" if node.attr == "inputs" else "OUTPUT"
            self.edit(item, call, f'{holder}.interface.new_socket(name={self.text(args["name"])}, '
                                  f'in_out="{direction}", socket_type={self.text(kind)})')

    def plan(self):
        assignments = {}
        for item, node, info in self.pending:
            parent = self.parents[node]
            if isinstance(parent, ast.Assign) and parent.targets == [node] and "owner" in info:
                key = self.blocks[parent], info["owner"], item["rule"]
                assignments.setdefault(key, []).append(parent)

        for item, node, info in self.pending:
            rule = item["rule"]
            if rule == "node_name":
                item["name"] = info["name"]
                if info["name"] not in self.renamed:
                    self.locale(item, node, info)
                continue
            if rule == "exr_depth_switch":
                codec, stmt = info["codec"], info["stmt"]
                if (self.blocks[codec] == self.blocks[stmt] and isinstance(codec, ast.Assign)
                        and isinstance(codec.value, ast.Constant) and len(codec.targets) == 1
                        and isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
                    self.edit(item, codec, self.text(stmt))
                    self.edit(item, stmt, self.text(codec.targets[0]) + ' = "ZIP"')
                continue
            parent = self.parents[node]
            holder = self.text(node.value)
            if rule.startswith("group_"):
                self.group_socket(item, node, holder)
            elif rule == "camera_visibility" and isinstance(parent, ast.Attribute) and parent.attr == "camera":
                if isinstance(parent.ctx, ast.Store):
                    self.edit(item, parent, holder + ".visible_camera")
            elif rule == "split_normals" and isinstance(parent, ast.Call) and not self.has_normals:
                if not parent.args and not parent.keywords and isinstance(self.parents[parent], ast.Expr):
                    self.edit(item, parent, "normals = " + holder + ".corner_normals")
            elif isinstance(parent, ast.Assign) and parent.targets == [node]:
                owner = self.blocks[parent], info["owner"]
                value = parent.value
                literal = value.value if isinstance(value, ast.Constant) else None
                samples = self.samples.get(owner, [])
                if rule == "cycles_integrator" and literal in ("PATH", "BRANCHED_PATH"):
                    self.edit(item, parent, "pass" if literal == "PATH" or samples else holder + ".samples = 64")
                elif rule == "square_samples":
                    if literal is False:
                        self.edit(item, parent, "pass")
                    elif (literal is True and len(samples) == 1 and samples[0].lineno < parent.lineno
                          and isinstance(samples[0].value, ast.Constant) and type(samples[0].value.value) is int):
                        self.edit(item, parent, f"{holder}.samples = {self.text(samples[0].value)} ** 2")
                elif rule.startswith("tile_") and isinstance(node.value, ast.Attribute) and type(literal) is int:
                    tiles = assignments.get((*owner, "tile_x"), []) + assignments.get((*owner, "tile_y"), [])
                    if all(self.text(t.value) == self.text(value) for t in tiles):
                        scene = self.text(node.value.value)
                        self.edit(item, parent, f"{scene}.cycles.tile_size = {self.text(value)}"
                                  if parent is tiles[0] else "pass")
                elif rule in ("smooth_angle", "auto_smooth"):
                    auto = assignments.get((*owner, "auto_smooth"), [])
                    angles = assignments.get((*owner, "smooth_angle"), [])
                    if len(auto) > 1 or len(angles) > 1:
                        continue
                    if auto and not (isinstance(auto[0].value, ast.Constant) and auto[0].value.value is True):
                        continue
                    angle = self.text(angles[0].value) if angles else "0.523599"
                    self.edit(item, parent, "pass" if angles and parent in auto
                              else f"{holder}.set_sharp_from_angle(angle={angle})")

    def apply(self):
        pieces, cursor = [], 0
        for start, end, text in sorted(self.edits):
            if start < cursor:
                return self.source
            pieces.extend((self.raw[cursor:start], text))
            cursor = end
        pieces.append(self.raw[cursor:])
        return b"".join(pieces).decode()


def _analyze(source, strict):
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, ValueError):
        raise SyntaxError("Cannot parse Python source") from None
    inspector = Inspector(source, tree)
    inspector.visit(tree)
    inspector.plan()
    findings = [f for f in inspector.findings if "name" not in f or f["name"] not in inspector.renamed]
    findings.sort(key=lambda f: (f["line"], f["column"]))
    for item in findings:
        item["blocking"] = strict or item["rule"] != "node_name"
    return findings, inspector


def lint_script(source: str, *, fix: bool = False, strict_locale: bool = False) -> dict:
    """Check migration and locale hazards. With fix, return the edited source and recheck it."""
    if not isinstance(source, str):
        raise TypeError("Expected Python source text")
    bom = "\ufeff" if source.startswith("\ufeff") else ""
    source = source[len(bom):]
    findings, inspector = _analyze(source, strict_locale)
    result = {"target": _data()["target"]}
    if fix:
        fixed = inspector.apply()
        if fixed != source:
            try:
                findings, _ = _analyze(fixed, strict_locale)
            except SyntaxError:
                fixed = source
        if fixed == source:
            for item in findings:
                item["manual"] = True
        result["fixed"] = bom + fixed
    result.update(ok=not any(f["blocking"] for f in findings), findings=findings)
    return result
