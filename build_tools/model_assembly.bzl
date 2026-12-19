# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Finite build-owned assembly joins; no numerical or text semantics."""

load("//build_tools:loom_merge.bzl", "loom_merge")

_PUBLICATIONS = {
    "eos": "kEos",
    "text_and_turn": "kTextAndTurn",
    "eos_and_turn": "kEosAndTurn",
    "three_stops": "kThreeStops",
    "host_managed": "kHostManaged",
}

# Ordinary admission bounds maxT at 512. The existing epoch covers maxT,
# including non-power-of-two maxima; singleton has its own existing root.
_SHAPE_ROWS = [2, 4, 8, 16, 32, 64, 128, 256]

def _shape_root(family, rows):
    return "generated." + family + "_t" + str(rows) + "_epoch"

def shape_roots(family):
    """Return the shared bucket roots for one execution namespace."""
    return [_shape_root(family, rows) for rows in _SHAPE_ROWS]

def _identifier(value):
    if not value or value[0] not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_":
        fail("invalid assembly identifier: " + value)
    for c in value.elems():
        if c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789":
            fail("invalid assembly identifier: " + value)

def _loom_identity(value):
    # Loom symbols and architecture metadata allow hyphens; C++ names do not.
    _identifier(value.replace("-", "_"))
    if value.startswith("-"):
        fail("invalid assembly identity: " + value)

def _label(value):
    if not value.startswith("//") or ":" not in value or "\\" in value:
        fail("invalid assembly source/product label: " + value)
    for c in value.elems():
        if c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789/.:+-":
            fail("invalid assembly source/product label: " + value)
    for part in value.replace(":", "/").split("/")[2:]:
        if part in ["", ".", ".."]:
            fail("invalid assembly source/product path: " + value)

def ordinary_assembly(family, resource_stem, unsupported, publication = None, context_limit = None, runtime_pool_keys = ["loom_port.attention.pool_capacity"], architecture_srcs = [], implementation_srcs = [], publisher_symbol = None, source_facts_symbol = None, specialized_decode = True, execution_backbone = None, backbone_excluded_srcs = [], owning_package = None, shared_kv_plane = False):
    """Declare an existing ordinary seven-buffer boundary and its source closure."""
    owning_package = owning_package or "lib/architectures/" + family
    return struct(
        family = family,
        owning_package = owning_package,
        runtime_pool_keys = runtime_pool_keys,
        resource_stem = resource_stem,
        architecture_srcs = architecture_srcs,
        implementation_srcs = implementation_srcs,
        execution_backbone = execution_backbone,
        backbone_excluded_srcs = backbone_excluded_srcs,
        shared_kv_plane = shared_kv_plane,
        publication = publication,
        context_limit = context_limit,
        unsupported = unsupported,
        publisher_symbol = publisher_symbol or ("loom_port_publish_epoch_id" if runtime_pool_keys == ["loom_port.attention.pool_capacity"] else family + "_publish_epoch_id"),
        source_facts_symbol = source_facts_symbol,
        roots = ["generated." + family + "_epoch"] + (["generated." + family + "_decode_epoch"] if specialized_decode else []) + (shape_roots(family) if specialized_decode else []),
        decode_root = "generated." + family + "_decode_epoch" if specialized_decode else None,
        products = ["//" + owning_package + ":" + name for name in ["implementation", "prepare_library", "execution"]],
        ordinary = True,
    )

def custom_assembly(family, resource_stem, publication, context_limit, roots, products, runtime_pool_keys = [], decode_root = None, clamped_prefill_family = None):
    """Register real custom products without generating their host/numerical ABI."""
    return struct(
        family = family,
        runtime_pool_keys = runtime_pool_keys,
        resource_stem = resource_stem,
        publication = publication,
        context_limit = context_limit,
        roots = roots + (shape_roots(clamped_prefill_family) if clamped_prefill_family else []),
        clamped_prefill_family = clamped_prefill_family,
        decode_root = decode_root,
        products = products,
        ordinary = False,
    )

def _execution_backbone(entry):
    return getattr(entry, "execution_backbone", None) or entry.family

def _validate_reuse(entry, families):
    target = families.get(entry.execution_backbone)
    if not target or not target.ordinary or target.family == entry.family or target.execution_backbone:
        fail("execution backbone requires a distinct ordinary family with its own sources: " + entry.family)
    if entry.decode_root and not target.decode_root:
        fail("incompatible roots for reused execution sources: " + entry.family)
    if entry.runtime_pool_keys != target.runtime_pool_keys:
        fail("incompatible runtime pool keys for reused execution sources: " + entry.family)
    if entry.architecture_srcs or entry.implementation_srcs or entry.backbone_excluded_srcs:
        fail("reused execution sources must come from the backbone: " + entry.family)
    if entry.publication != target.publication:
        fail("incompatible publication policy for execution backbone: " + entry.family)

def validate_assemblies(entries):
    """Reject ambiguous finite membership before producing any generated source."""
    families = {}
    products = {}
    stems = {}
    for entry in entries:
        _loom_identity(entry.family)
        if len(entry.runtime_pool_keys) != len({key: True for key in entry.runtime_pool_keys}):
            fail("duplicate runtime pool key: " + entry.family)
        for key in entry.runtime_pool_keys:
            for part in key.split("."):
                _loom_identity(part)
        _identifier(entry.resource_stem)
        if entry.family in families:
            fail("duplicate assembly family: " + entry.family)
        families[entry.family] = entry
        if entry.resource_stem in stems:
            fail("duplicate assembly output identity: " + entry.resource_stem)
        stems[entry.resource_stem] = True
        if _spec_policy(entry) != (entry.context_limit == None):
            fail("incomplete assembly policy: " + entry.family)
        if (not _spec_policy(entry) and (entry.publication not in _PUBLICATIONS or entry.context_limit < 1)) or len(entry.products) != 3 or not entry.roots:
            fail("invalid assembly policy/products: " + entry.family)
        if entry.decode_root and (entry.decode_root not in entry.roots or entry.decode_root == entry.roots[0]):
            fail("invalid assembly decode root: " + entry.family)
        for product in entry.products:
            _label(product)
            if product in products:
                fail("duplicate assembly product: " + product)
            products[product] = True
        if entry.ordinary:
            _identifier(entry.publisher_symbol)
            if entry.publication == "host_managed":
                fail("host-managed assembly requires custom products")
            for src in entry.architecture_srcs + entry.implementation_srcs:
                _label(src)
            for src in entry.backbone_excluded_srcs:
                if src not in entry.architecture_srcs and src not in entry.implementation_srcs:
                    fail("backbone exclusion is absent from the owning sources: " + src)
    for entry in entries:
        if entry.ordinary and entry.execution_backbone != None:
            _validate_reuse(entry, families)

def _spec_policy(entry):
    return entry.publication == None

def assembly_products(entries):
    return {entry.products[i]: "k" + entry.resource_stem + suffix for entry in entries for i, suffix in enumerate(["Implementation", "Preparation", "Execution"])}

def _write_sources_impl(ctx):
    ctx.actions.write(ctx.outputs.header, ctx.attr.header_content)
    ctx.actions.write(ctx.outputs.source, ctx.attr.source_content)
    return [DefaultInfo(files = depset([ctx.outputs.source]))]

_write_sources = rule(
    implementation = _write_sources_impl,
    attrs = {
        "header_content": attr.string(mandatory = True),
        "source_content": attr.string(mandatory = True),
        "header": attr.output(mandatory = True),
        "source": attr.output(mandatory = True),
    },
)

_BANNER = "// Generated from finite assembly declarations; do not edit.\n"

def native_registry(name, entries):
    """Emit the existing ArchitectureFiles selector; paths stay resource-owned."""
    validate_assemblies(entries)
    header = _BANNER + '#pragma once\n#include "lib/loom_port/configuration.h"\nnamespace hrx::loom_port::internal {\n'
    header += "\n".join(["bool " + e.source_facts_symbol + "(FILE *, uint64_t, model::ModelDescriptor *, std::string *);" for e in entries if getattr(e, "source_facts_symbol", None)]) + "\n"
    header += "\n".join([
        "inline constexpr char k" + e.resource_stem + "ExecutionBackbone[] = " + json.encode(_execution_backbone(e)) + ";"
        for e in entries
        if getattr(e, "execution_backbone", None)
    ]) + "\n"
    header += "}\n"
    source = _BANNER + '#include "tools/model/architecture_spec.h"\n#include "lib/loom_port/publication_internal.h"\n#include "lib/loom_port/architectures.h"\n#include "lib/loom_port/assembly_registry.h"\n#include "lib/serving/library_resources.h"\nnamespace hrx::loom_port {\n'
    source += "const ArchitectureFiles *SelectArchitecture(std::string_view family) {\n  static const ArchitectureFiles entries[] = {\n"
    for e in entries:
        resources = ["resources::k" + e.resource_stem + suffix for suffix in ["Implementation", "Preparation", "Execution"]]
        shape_family = getattr(e, "clamped_prefill_family", None)
        buckets = ["{" + str(rows) + ", " + json.encode(_shape_root(shape_family, rows)) + "}" for rows in _SHAPE_ROWS] if shape_family else []
        source += "    {" + ", ".join([json.encode(e.family)] + resources + ["resources::kWeights", json.encode("loom-port-" + e.family), "{" + ", ".join([json.encode(root) for root in e.roots]) + "}", ("internal::SpecPublicationLayout(" + json.encode(e.family) + ")") if _spec_policy(e) else "PublicationLayout::" + _PUBLICATIONS[e.publication], ("model::FindArchitectureSpec(" + json.encode(e.family) + ")->context_limit") if _spec_policy(e) else str(e.context_limit), json.encode(e.decode_root) if e.decode_root else "nullptr", "internal::" + e.source_facts_symbol if getattr(e, "source_facts_symbol", None) else "nullptr", "{" + ", ".join([json.encode(key) for key in e.runtime_pool_keys]) + "}", json.encode(_execution_backbone(e)), "{" + ", ".join(buckets) + "}"]) + "},\n"
    source += "  };\n  for (const auto &entry : entries)\n    if (family == entry.family) return &entry;\n  return nullptr;\n}\n}\n"
    _write_sources(name = name, header = "assembly_registry.h", source = "assembly_registry.cc", header_content = header, source_content = source)

def _write_loom_impl(ctx):
    ctx.actions.write(ctx.outputs.out, ctx.attr.content)
    return [DefaultInfo(files = depset([ctx.outputs.out]))]

_write_loom = rule(
    implementation = _write_loom_impl,
    attrs = {"content": attr.string(mandatory = True), "out": attr.output(mandatory = True)},
)

_PRINTABLE = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
_HEX = "0123456789abcdef"

def _hex_ascii(value):
    result = ""
    for c in value.elems():
        number = _PRINTABLE.find(c) + 32
        if number < 32:
            fail("ordinary diagnostic/root must use printable ASCII")
        result += _HEX[number // 16] + _HEX[number % 16]
    return result

def _prepare(entry):
    binder = 'func.decl import("prepare") @config_i64(%stage: i32, %key: buffer, %value: i64)\n'
    for i, key in enumerate(entry.runtime_pool_keys):
        binder += "global.rodata.def @ordinary_pool_key_" + str(i) + ' = bytes("' + _hex_ascii(key) + '")\n'
    binder += "func.def public inline @ordinary.bind_pool(%stage: i32, %pool: i64) {\n"
    for i, _ in enumerate(entry.runtime_pool_keys):
        binder += "  %key" + str(i) + " = global.load @ordinary_pool_key_" + str(i) + " : buffer\n"
        binder += "  func.call @config_i64(%stage, %key" + str(i) + ", %pool) : (i32, buffer, i64)\n"
    binder += "  func.return\n}\n"
    source = binder + _BANNER + '''global.rodata.def @ordinary_root = bytes("ROOT_HEX")
global.rodata.def @ordinary_diagnostic = bytes("DIAGNOSTIC_HEX")
func.def public inline @ordinary.unsupported() -> (buffer) {
  %value = global.load @ordinary_diagnostic : buffer
  func.return %value : buffer
}
'''.replace("ROOT_HEX", _hex_ascii(entry.roots[0])).replace("DIAGNOSTIC_HEX", _hex_ascii(entry.unsupported))
    if entry.shared_kv_plane:
        source += """template.decl @ordinary.kv_planes_per_layer() -> (i64)
template.def<@ordinary.kv_planes_per_layer> priority(10) @ordinary_shared_kv_plane() -> (i64) {
  %one = scalar.constant 1 : i64
  template.return %one : i64
}
"""
    if entry.decode_root:
        source += '''config.decl @loom_port.serving.token_capacity : index
global.rodata.def @ordinary_decode_root = bytes("DECODE_HEX")
func.def public inline @ordinary.epoch_root(%tokens: i64) -> (buffer) {
  %prefill = global.load @ordinary_root : buffer
  %decode = global.load @ordinary_decode_root : buffer
  %capacity = config.get @loom_port.serving.token_capacity : index
  %one = index.constant 1 : index
  %one64 = scalar.constant 1 : i64
  %multiple = index.cmp ugt, %capacity, %one : index
  %singleton = scalar.cmpi eq, %tokens, %one64 : i64
  %specialized = scalar.andi %multiple, %singleton : i1
  %selected = scf.select %specialized, %decode, %prefill : buffer
  func.return %selected : buffer
}
'''.replace("DECODE_HEX", _hex_ascii(entry.decode_root))
    else:
        source += """func.def public inline @ordinary.epoch_root(%tokens: i64) -> (buffer) {
  %value = global.load @ordinary_root : buffer
  func.return %value : buffer
}
"""
    source += _shape_preparation(entry)
    return source

def _shape_preparation(entry):
    source = "func.decl @ordinary_declare_stage(%root: buffer, %tokens: i64, %weights: buffer, %pool: i64) -> (i32)\n"
    source += "func.def public inline @ordinary.state_bytes() -> (offset) {\n  %bytes = index.constant 44 : offset\n  func.return %bytes : offset\n}\n"
    for rows in _SHAPE_ROWS if entry.decode_root else []:
        source += "global.rodata.def @ordinary_shape_" + str(rows) + ' = bytes("' + _hex_ascii(_shape_root(entry.family, rows)) + '")\n'
    source += "func.def @ordinary.prepare_shapes(%state: buffer, %capacity: i64, %fallback: i32, %weights: buffer, %pool: i64) -> (i32) {\n  %count0 = scalar.constant 0 : i32\n"
    source += "  %origin = index.constant 0 : offset\n  %commands = buffer.view %state[%origin] : buffer -> view<11xi32>\n"
    for i, rows in enumerate(_SHAPE_ROWS):
        suffix = str(rows)
        source += "  %rows" + suffix + " = scalar.constant " + suffix + " : i64\n"
        if entry.decode_root:
            source += "  %needed" + suffix + " = scalar.cmpi ult, %rows" + suffix + ", %capacity : i64\n"
            source += "  %stage" + suffix + " = scf.if %needed" + suffix + " -> (i32) {\n"
            source += "    %root = global.load @ordinary_shape_" + suffix + " : buffer\n"
            source += "    %stage = func.call @ordinary_declare_stage(%root, %rows" + suffix + ", %weights, %pool) : (buffer, i64, buffer, i64) -> (i32)\n    scf.yield %stage : i32\n  } else {\n    scf.yield %fallback : i32\n  }\n"
            source += "  %increment" + suffix + " = scalar.extui %needed" + suffix + " : i1 to i32\n"
            source += "  %count" + str(i + 1) + " = scalar.addi %count" + str(i) + ", %increment" + suffix + " : i32\n"
        source += "  %slot" + suffix + " = index.constant " + str(i + 3) + " : index\n"
        stage = "%stage" + suffix if entry.decode_root else "%fallback"
        source += "  view.store " + stage + ", %commands[%slot" + suffix + "] : i32, view<11xi32>\n"
    source += "  func.return " + ("%count8" if entry.decode_root else "%count0") + " : i32\n}\n"
    return source

def _shape_epoch(entry, rows):
    # Canonical entries receive this declaration from their shared parse context.
    capacity = "" if entry.runtime_pool_keys == ["loom_port.attention.pool_capacity"] else "config.decl @loom_port.serving.token_capacity : index\n"
    return _BANNER + capacity + """command.decl @loom_port.model.execute(%rows: index) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %input_ids: buffer, %selected_ids: buffer)
kernel.decl @PUBLISHER() launch(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer)
command.def public @ROOT() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %input_ids: buffer, %output_ids: buffer) {
  %capacity = config.get @loom_port.serving.token_capacity : index
  %bucket = index.constant ROWS : index
  %bounded = index.cmp ult, %bucket, %capacity : index
  %rows = scf.select %bounded, %bucket, %capacity : index
  %selected_bytes = index.constant 16 : offset
  %selected_ids = buffer.alloca<global> align(256) %selected_bytes : buffer
  command.launch @loom_port.model.execute[%rows](%parameters, %residual, %epoch, %map, %cache, %input_ids, %selected_ids) : [index](buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @PUBLISHER(%epoch, %selected_ids, %output_ids) : (buffer, buffer, buffer)
  command.return
}
""".replace("PUBLISHER", entry.publisher_symbol).replace("ROOT", _shape_root(entry.family, rows)).replace("ROWS", str(rows))

def _shape_control(entry):
    source = "func.def @ordinary.shape_stage(%state: buffer, %workload: i32, %fallback: i32) -> (i32) {\n"
    previous = "%fallback"
    source += "  %origin = index.constant 0 : offset\n  %commands = buffer.view %state[%origin] : buffer -> view<11xi32>\n"
    for i in range(len(_SHAPE_ROWS) - 1, -1, -1):
        rows = str(_SHAPE_ROWS[i])
        source += "  %rows" + rows + " = scalar.constant " + rows + " : i32\n"
        source += "  %fits" + rows + " = scalar.cmpi ule, %workload, %rows" + rows + " : i32\n"
        source += "  %slot" + rows + " = index.constant " + str(i + 3) + " : index\n"
        source += "  %stage" + rows + " = view.load %commands[%slot" + rows + "] : view<11xi32> -> i32\n"
        source += "  %selected" + rows + " = scf.select %fits" + rows + ", %stage" + rows + ", " + previous + " : i32\n"
        previous = "%selected" + rows
    return source + "  func.return " + previous + " : i32\n}\n"

def custom_shape_products(family, capacity_symbol, epoch_command):
    """Share bucket policy around a custom complete row-parametric epoch."""
    _identifier(family)
    for symbol in [capacity_symbol, epoch_command]:
        for part in symbol.split("."):
            _identifier(part)
    entry = struct(family = family, decode_root = "generated." + family + "_decode_epoch")
    _write_loom(name = "shape_prepare_source", out = "generated_shape_prepare.loom", content = _shape_preparation(entry))
    _write_loom(name = "shape_control_source", out = "generated_shape_control.loom", content = _shape_control(entry))
    sources = []
    for rows in _SHAPE_ROWS:
        name = "shape_t" + str(rows) + "_epoch_source"
        source = _BANNER + """config.decl @CAPACITY : index
command.decl @EPOCH(%rows: index) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %input_ids: buffer, %output_ids: buffer)
command.def public @ROOT() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %input_ids: buffer, %output_ids: buffer) {
  %capacity = config.get @CAPACITY : index
  %bucket = index.constant ROWS : index
  %bounded = index.cmp ult, %bucket, %capacity : index
  %rows = scf.select %bounded, %bucket, %capacity : index
  command.launch @EPOCH[%rows](%parameters, %residual, %epoch, %map, %cache, %input_ids, %output_ids) : [index](buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}
""".replace("CAPACITY", capacity_symbol).replace("EPOCH", epoch_command).replace("ROOT", _shape_root(family, rows)).replace("ROWS", str(rows))
        _write_loom(name = name, out = "generated_t" + str(rows) + "_epoch.loom", content = source)
        sources.append(":" + name)
    native.filegroup(name = "shape_epoch_sources", srcs = sources)

def _epoch(entry, decode = False):
    model = "@loom_port.model.decode_model" if decode else "@loom_port.model.model"
    root = entry.decode_root if decode else entry.roots[0]
    return _BANNER + """command.decl MODEL() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_ids: buffer, %selected_ids: buffer)
kernel.decl @PUBLISHER() launch(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer)
command.def public @ROOT() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_ids: buffer, %output_ids: buffer) {
  %selected_bytes = index.constant 16 : offset
  %selected_ids = buffer.alloca<global> align(256) %selected_bytes : buffer
  command.launch MODEL(%parameters, %residual, %epoch, %rows, %state, %input_ids, %selected_ids) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @PUBLISHER(%epoch, %selected_ids, %output_ids) : (buffer, buffer, buffer)
  command.return
}
""".replace("MODEL", model).replace("ROOT", root).replace("PUBLISHER", entry.publisher_symbol)

def _effective_stop_publisher(entry):
    return _BANNER + """config.decl @FAMILY.publication.end_text_id : i32
config.decl @FAMILY.publication.end_turn_id : i32
template.decl @llm.publication.epoch_effective_stops(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer)
kernel.def @PUBLISHER() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer) {
  %first = config.get @FAMILY.publication.end_text_id : i32
  %second = config.get @FAMILY.publication.end_turn_id : i32
  template.apply<@llm.publication.epoch_effective_stops>(%epoch, %selected_ids, %output_ids) : (buffer, buffer, buffer)
  kernel.return
}
""".replace("FAMILY", entry.family).replace("PUBLISHER", entry.publisher_symbol)

def _control(entry):
    slots = {
        "eos": ["eos_id"],
        "text_and_turn": ["end_text_id", "end_turn_id"],
        "eos_and_turn": ["eos_id", "end_turn_id"],
        "three_stops": ["end_text_id", "end_message_id", "end_turn_id"],
    }.get(entry.publication, [])
    source = _BANNER
    prefix = entry.family + ".publication."
    for slot in ([] if entry.runtime_pool_keys == ["loom_port.attention.pool_capacity"] else slots):
        source += "config.decl @" + prefix + slot + " : i32\n"
    source += "config.decl @loom_port.publication.terminal_id : i32\n"
    source += "func.def " + ("inline " if entry.publication == "three_stops" else "") + "@loom_port.serving.terminal_id() -> (i32) {\n  %terminal = config.get @loom_port.publication.terminal_id : i32\n  func.return %terminal : i32\n}\n"
    source += "func.decl pure @llm.publication.map_effective_stops(%token: i32, %terminal: i32) -> (i32)\n"
    source += "func.def public inline @loom_port_serving_native_token(%token: i32, %terminal: i32) -> (i32) {\n  %mapped = func.call pure @llm.publication.map_effective_stops(%token, %terminal) : (i32, i32) -> (i32)\n  func.return %mapped : i32\n}\n"
    return source + _shape_control(entry)

def ordinary_products(entry, assemblies = [], extra_prepare_srcs = []):
    """Generate only the existing ordinary shell; preserve authored model order."""
    if not entry.ordinary or native.package_name() != entry.owning_package:
        fail("ordinary products must be declared in their owning architecture package")
    _write_loom(name = "ordinary_prepare_source", out = "generated_prepare.loom", content = _prepare(entry))
    _write_loom(name = "ordinary_epoch_source", out = "generated_epoch.loom", content = _epoch(entry))
    _write_loom(name = "ordinary_control_source", out = "generated_control_core.loom", content = _control(entry))
    backbone = {assembly.family: assembly for assembly in assemblies}[entry.execution_backbone] if entry.execution_backbone else entry
    excluded = backbone.backbone_excluded_srcs if entry.execution_backbone else []
    architecture_srcs = [src for src in backbone.architecture_srcs if src not in excluded]
    if entry.runtime_pool_keys == ["loom_port.attention.pool_capacity"]:
        architecture_srcs += ["//lib/serving:model_config.loom", "//lib/programs/output:publication.loom"]
    elif entry.execution_backbone:
        _write_loom(name = "ordinary_publication_source", out = "generated_publication.loom", content = _effective_stop_publisher(entry))
        architecture_srcs.append(":ordinary_publication_source")
    architecture_srcs.append(":ordinary_epoch_source")
    if entry.decode_root:
        _write_loom(name = "ordinary_decode_epoch_source", out = "generated_decode_epoch.loom", content = _epoch(entry, decode = True))
        architecture_srcs.append(":ordinary_decode_epoch_source")
    if entry.decode_root:
        for rows in _SHAPE_ROWS:
            name = "ordinary_t" + str(rows) + "_epoch_source"
            _write_loom(name = name, out = "generated_t" + str(rows) + "_epoch.loom", content = _shape_epoch(entry, rows))
            architecture_srcs.append(":" + name)
    native.filegroup(name = "architecture_sources", srcs = architecture_srcs)
    srcs = architecture_srcs + [src for src in backbone.implementation_srcs if src not in excluded]
    declarations = "//lib/serving:model_config.loom" if entry.runtime_pool_keys == ["loom_port.attention.pool_capacity"] else None
    loom_merge(name = "implementation", srcs = srcs, declarations = declarations)
    loom_merge(name = "implementation_text", srcs = srcs, declarations = declarations, testonly = True, output_format = "text")
    loom_merge(name = "prepare_library", srcs = [":ordinary_prepare_source", "//lib/serving:ordinary_prepare.loom"] + extra_prepare_srcs)
    control_srcs = [":ordinary_control_source", "//lib/serving:fixed_epoch_abi.loom", "//lib/serving:ordinary_control.loom", "//lib/serving:ordinary_plan.loom"]
    control_srcs.append("//lib/kernels/publication:two_stops.loom")
    loom_merge(name = "execution", srcs = control_srcs)
