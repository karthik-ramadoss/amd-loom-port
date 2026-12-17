# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Device setup for the split-context correctness matrix, not benchmark inputs.

The initializer computes KV values. The exact checker reads independent packed
CPU patterns and a forward-built page inverse, including the biased lane zero.
Only the observed small owners remain host-backed; the cache is command-private.
"""

import math
import re
import struct

CHUNK = 4096
MAX_TOKENS = 8192
PREFIX = 642


def definition(text, heading):
    match = re.search(re.escape(heading) + r"[^\n]*\n.*?^\}", text, re.M | re.S)
    assert match, heading
    return match[0]


def udiv(name, left, right, op="div"):
    return f"""%{name}_a = index.cast %{left} : index to i32
%{name}_b = index.cast %{right} : index to i32
%{name}_v = scalar.{op}ui %{name}_a,%{name}_b : i32
%{name} = index.cast %{name}_v : i32 to index
"""


def indent(text, spaces):
    return "\n".join(" " * spaces + line for line in text.splitlines()) + "\n"


def config(grain, max_size=134217728):
    return f"""  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  %extra = index.constant {grain-1} : index
  %grain = index.constant {grain} : index
  %bounded = index.assume %size [range(%size, 1, {max_size})] : index
  %rounded = index.add %bounded,%extra : index
  %groups = index.div %rounded,%grain : index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one) : index
"""


def coordinates(
    kh, h, checker, padding=0, layer=1, max_tokens=MAX_TOKENS, prefix=PREFIX
):
    text = f"""%origin = index.constant 0 : offset
%zero = index.constant 0 : index
%one = index.constant 1 : index
%width = index.constant {kh*h} : index
%head_width = index.constant {h} : index
%page_size = index.constant 64 : index
%prefix = index.constant {prefix} : index
%plane = index.mul %physical,%width : index
%layer_planes = index.constant {2*layer} : index
%layer_start = index.mul %plane,%layer_planes : index
%ks = index.add %prefix,%layer_start : index
%vs = index.add %ks,%plane : index
%end = index.add %vs,%plane : index
%kl = index.cmp uge,%i,%ks : index
%kh = index.cmp ult,%i,%vs : index
%vl = index.cmp uge,%i,%vs : index
%vh = index.cmp ult,%i,%end : index
%is_key = scalar.andi %kl,%kh : i1
%is_value = scalar.andi %vl,%vh : i1
%data = scalar.ori %is_key,%is_value : i1
%poison = scalar.constant 32767 : i16
"""
    if padding:
        text = text.replace(
            "%plane = index.mul %physical,%width : index",
            f"%row_width = index.constant {kh*h+padding} : index\n%plane = index.mul %physical,%row_width : index",
        )
        text = text.replace(
            "%data = scalar.ori %is_key,%is_value : i1",
            """%region = scalar.ori %is_key,%is_value : i1
%data = scf.if %region -> (i1) {
  %start0 = scf.select %is_key,%ks,%vs : index
  %relative0 = index.sub %i,%start0 : index
"""
            + indent(udiv("column0", "relative0", "row_width", "rem"), 2)
            + """  %column_live = index.cmp ult,%column0,%width : index
  scf.yield %column_live : i1
} else { %no = scalar.constant false : i1
  scf.yield %no : i1
}""",
        )
    inside = "%start = scf.select %is_key,%ks,%vs : index\n%relative = index.sub %i,%start : index\n"
    inside += udiv("row", "relative", "row_width" if padding else "width") + udiv(
        "column", "relative", "row_width" if padding else "width", "rem"
    )
    inside += "%paged = index.cmp ne,%pool,%zero : index\n%token0 = scf.if %paged -> (index) {\n"
    paged = udiv("block", "row", "page_size") + udiv(
        "within", "row", "page_size", "rem"
    )
    if checker:
        paged += """%table = global.load @fixture.context_gpu.pages : buffer
%pages = buffer.view %table[%origin] : buffer -> view<16512xi32>
%table_width = index.constant 128 : index
%base = index.mul %blocks,%table_width : index
%raw_at = index.add %base,%block : index
%at = index.assume %raw_at [range(%raw_at, 128, 16511)] : index
%logical32 = view.load %pages[%at] : view<16512xi32> -> i32
%logical = index.cast %logical32 : i32 to index
"""
    else:
        paged += """%seven = index.constant 7 : index
%minus_one = index.sub %blocks,%one : index
%shift = index.mul %minus_one,%seven : index
%adjusted = index.add %block,%shift : index
%product = index.mul %adjusted,%inverse : index
"""
        paged += udiv("logical", "product", "blocks", "rem")
    paged += "%row_base = index.mul %logical,%page_size : index\n%t = index.add %row_base,%within : index\nscf.yield %t : index\n"
    inside += indent(paged, 2) + "} else { scf.yield %row : index }\n"
    inside += (
        f"%token = index.assume %token0 [range(%token0, 0, {max_tokens-1})] : index\n"
    )
    inside += udiv("head", "column", "head_width") + udiv(
        "channel", "column", "head_width", "rem"
    )
    return text, inside


def computed_value(style="biased"):
    text = """%value = scf.if %is_key -> (f32) {
  %three = index.constant 3 : index
  %seventeen = index.constant 17 : index
  %thirty_two = index.constant 32 : index
  %h3 = index.mul %head,%three : index
  %th = index.add %token,%h3 : index
  %code = index.add %th,%channel : index
"""
    text += indent(udiv("code_mod", "code", "seventeen", "rem"), 2)
    text += """  %mi = index.cast %code_mod : index to i32
  %eight = scalar.constant 8 : i32
  %signed = scalar.subi %mi,%eight : i32
  %f = scalar.sitofp %signed : i32 to f32
  %scale = scalar.constant 0.015625 : f32
  %plain = scalar.mulf %f,%scale : f32
"""
    text += indent(udiv("segment", "token", "thirty_two"), 2)
    text += """  %si = index.cast %segment : index to i32
  %sf = scalar.uitofp %si : i32 to f32
  %bias = scalar.mulf %sf,%scale : f32
  %lane_zero = index.cmp eq,%channel,%zero : index
  %with_bias = scalar.addf %plain,%bias : f32
  %key = scf.select %lane_zero,%with_bias,%plain : f32
  scf.yield %key : f32
} else {
  %thirteen = index.constant 13 : index
  %five = index.constant 5 : index
  %seven_v = index.constant 7 : index
"""
    for name, left, right in [
        ("tm", "token", "thirteen"),
        ("hm", "head", "five"),
        ("cm", "channel", "seven_v"),
    ]:
        text += indent(udiv(name, left, right, "rem"), 2)
    text += """  %ti = index.cast %tm : index to i32
  %hi = index.cast %hm : index to i32
  %ci = index.cast %cm : index to i32
  %six = scalar.constant 6 : i32
  %signed = scalar.subi %ti,%six : i32
  %tf = scalar.sitofp %signed : i32 to f32
  %hf = scalar.uitofp %hi : i32 to f32
  %cf = scalar.uitofp %ci : i32 to f32
  %s8 = scalar.constant 0.125 : f32
  %s16 = scalar.constant 0.0625 : f32
  %s32 = scalar.constant 0.03125 : f32
  %a = scalar.mulf %tf,%s8 : f32
  %b = scalar.mulf %hf,%s16 : f32
  %c = scalar.mulf %cf,%s32 : f32
  %ab = scalar.addf %a,%b : f32
  %v = scalar.addf %ab,%c : f32
  scf.yield %v : f32
}
%half = scalar.fptrunc %value : f32 to f16
%bits = scalar.bitcast %half : f16 to i16
scf.yield %bits : i16
"""
    if style == "plain":
        first = text.index("  %segment_a = ")
        last = text.index("} else {")
        text = text[:first] + "  scf.yield %plain : f32\n" + text[last:]
    elif style == "cancel":
        text = (
            """%pattern_first = index.cmp eq,%token,%zero : index
%pattern_lane = index.cmp ule,%channel,%one : index
%pattern_both = scalar.andi %pattern_first,%pattern_lane : i1
%pattern_large = scalar.constant 32768.0 : f32
%pattern_zero = scalar.constant 0.0 : f32
%pattern_one = scalar.constant 1.0 : f32
%pattern_key = scf.select %pattern_both,%pattern_large,%pattern_zero : f32
%pattern_base = scf.select %pattern_first,%pattern_one,%pattern_zero : f32
%pattern_seven = index.constant 7 : index
"""
            + udiv("pattern_lm", "channel", "pattern_seven", "rem")
            + """%pattern_li = index.cast %pattern_lm : index to i32
%pattern_lf = scalar.uitofp %pattern_li : i32 to f32
%pattern_scale = scalar.constant 0.03125 : f32
%pattern_tail = scalar.mulf %pattern_lf,%pattern_scale : f32
%pattern_value = scalar.addf %pattern_base,%pattern_tail : f32
%value = scf.select %is_key,%pattern_key,%pattern_value : f32
%half = scalar.fptrunc %value : f32 to f16
%bits = scalar.bitcast %half : f16 to i16
scf.yield %bits : i16
"""
        )
    else:
        assert style == "biased", style
    return text


def expected_periodic_value(kh, h, style):
    assert style in ("plain", "cancel")
    symbol = f"fixture.context_gpu.k{kh}h{h}" + ("_cancel" if style == "cancel" else "")
    result = "%bits = scf.if %is_key -> (i16) {\n"
    for role, period in [("keys", 17), ("values", 13)]:
        if style == "cancel":
            phase = "%pattern_first = index.cmp eq,%token,%zero : index\n%phase = scf.select %pattern_first,%zero,%one : index\n"
            period = 2
        else:
            phase = f"%period = index.constant {period} : index\n" + udiv(
                "phase", "token", "period", "rem"
            )
        phase += f"""%row_base = index.mul %phase,%width : index
%raw_at = index.add %row_base,%column : index
%at = index.assume %raw_at [range(%raw_at, 0, {period*kh*h-1})] : index
%bank = global.load @{symbol}.{role} : buffer
%view = buffer.view %bank[%origin] : buffer -> view<{period*kh*h}xi16>
%v = view.load %view[%at] : view<{period*kh*h}xi16> -> i16
scf.yield %v : i16
"""
        result += indent(phase, 2)
        result += "} else {\n" if role == "keys" else "}\nscf.yield %bits : i16\n"
    return result


def expected_value(kh, h, style="biased"):
    if style != "biased":
        return expected_periodic_value(kh, h, style)
    symbol = f"fixture.context_gpu.k{kh}h{h}"
    text = f"""%lane_zero = index.cmp eq,%channel,%zero : index
%bits = scf.if %is_key -> (i16) {{
  %key_bits = scf.if %lane_zero -> (i16) {{
    %heads = index.constant {kh} : index
    %row_base = index.mul %token,%heads : index
    %raw_at = index.add %row_base,%head : index
    %at = index.assume %raw_at [range(%raw_at, 0, {8192*kh-1})] : index
    %bank = global.load @{symbol}.lane_zero : buffer
    %view = buffer.view %bank[%origin] : buffer -> view<{8192*kh}xi16>
    %v = view.load %view[%at] : view<{8192*kh}xi16> -> i16
    scf.yield %v : i16
  }} else {{
    %period = index.constant 17 : index
"""
    text += indent(udiv("key_phase", "token", "period", "rem"), 4)
    text += f"""    %row_base = index.mul %key_phase,%width : index
    %raw_at = index.add %row_base,%column : index
    %at = index.assume %raw_at [range(%raw_at, 0, {17*kh*h-1})] : index
    %bank = global.load @{symbol}.keys : buffer
    %view = buffer.view %bank[%origin] : buffer -> view<{17*kh*h}xi16>
    %v = view.load %view[%at] : view<{17*kh*h}xi16> -> i16
    scf.yield %v : i16
  }}
  scf.yield %key_bits : i16
}} else {{
  %period = index.constant 13 : index
"""
    text += indent(udiv("value_phase", "token", "period", "rem"), 2)
    text += f"""  %row_base = index.mul %value_phase,%width : index
  %raw_at = index.add %row_base,%column : index
  %at = index.assume %raw_at [range(%raw_at, 0, {13*kh*h-1})] : index
  %bank = global.load @{symbol}.values : buffer
  %view = buffer.view %bank[%origin] : buffer -> view<{13*kh*h}xi16>
  %v = view.load %view[%at] : view<{13*kh*h}xi16> -> i16
  scf.yield %v : i16
}}
scf.yield %bits : i16
"""
    return text


def cache_symbol(kh, h, padding=0, layer=1, style="biased", prefix=PREFIX):
    suffix = f"_p{padding}_l{layer}" if padding or layer != 1 else ""
    return (
        f"fixture.context_gpu.k{kh}h{h}"
        + suffix
        + (f"_prefix{prefix}" if prefix != PREFIX else "")
        + ("_" + style if style != "biased" else "")
    )


def cache_kernels(
    kh,
    h,
    padding=0,
    layer=1,
    style="biased",
    max_tokens=MAX_TOKENS,
    max_size=134217728,
    prefix=PREFIX,
):
    symbol = cache_symbol(kh, h, padding, layer, style, prefix)
    params = "%size:index,%physical:index,%pool:index,%blocks:index,%inverse:index,%length:index"
    common, coords = coordinates(kh, h, False, padding, layer, max_tokens, prefix)
    body = common
    inner = coords + "%live = index.cmp ult,%token,%length : index\n"
    inner += (
        "%answer = scf.if %live -> (i16) {\n"
        + indent(computed_value(style), 2)
        + "} else { scf.yield %poison : i16 }\nscf.yield %answer : i16\n"
    )
    body += (
        "%bits = scf.if %data -> (i16) {\n"
        + indent(inner, 2)
        + "} else { scf.yield %poison : i16 }\n"
    )
    body += "%view = buffer.view %cache[%origin] : buffer -> view<[%size]xi16>\nview.store %bits,%view[%i] : i16,view<[%size]xi16>\n"
    init = f"kernel.def @{symbol}.initialize(%size:index) {{\n{config(256, max_size)}}} launch({params},%cache:buffer) {{\n"
    init += (
        "  %group = kernel.workgroup.id<x> : index\n  %lane = kernel.workitem.id<x> : index\n  %threads = index.constant 256 : index\n  %base = index.mul %group,%threads : index\n  %i = index.add %base,%lane : index\n  %valid = index.cmp ult,%i,%size : index\n  scf.if %valid {\n"
        + indent(body, 4)
        + "  }\n  kernel.return\n}\n"
    )
    common, coords = coordinates(kh, h, True, padding, layer, max_tokens, prefix)
    inner = (
        coords
        + "%prefix_live = index.cmp ult,%token,%length : index\n%first = index.cmp eq,%token,%append1 : index\n%second = index.cmp eq,%token,%append2 : index\n%appended = scalar.ori %first,%second : i1\n%live = scalar.ori %prefix_live,%appended : i1\n"
    )
    inner += (
        "%answer = scf.if %live -> (i16) {\n"
        + indent(expected_value(kh, h, style), 2)
        + "} else { scf.yield %poison : i16 }\nscf.yield %answer : i16\n"
    )
    want = (
        common
        + "%want = scf.if %data -> (i16) {\n"
        + indent(inner, 2)
        + "} else { scf.yield %poison : i16 }\n"
    )
    want += "%view = buffer.view %cache[%origin] : buffer -> view<[%size]xi16>\n%got = view.load %view[%i] : view<[%size]xi16> -> i16\n%different = scalar.cmpi ne,%got,%want : i16\n%flag = scalar.extui %different : i1 to i32\nscf.yield %flag : i32\n"
    verify = f"kernel.def @{symbol}.verify(%size:index) {{\n{config(CHUNK, max_size)}}} launch({params},%append1:index,%append2:index,%cache:buffer,%flags:buffer) {{\n"
    verify += (
        """  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %sixteen = index.constant 16 : index
  %threads = index.constant 256 : index
  %chunk = index.constant 4096 : index
  %base = index.mul %group,%chunk : index
  %first = index.add %base,%lane : index
  %zi = scalar.constant 0 : i32
  %sum = scf.for %j = [%zero to %sixteen step %one](%acc = %zi : i32) -> (i32) {
    %step = index.mul %j,%threads : index
    %i = index.add %first,%step : index
    %valid = index.cmp ult,%i,%size : index
    %bad = scf.if %valid -> (i32) {
"""
        + indent(want, 6)
        + """    } else { scf.yield %zi : i32 }
    %next = scalar.addi %acc,%bad : i32
    scf.yield %next : i32
  }
  %total = kernel.workgroup.reduce<addi> %sum : i32
  %leader = index.cmp eq,%lane,%zero : index
  scf.if %leader {
    %origin = index.constant 0 : offset
    %extra = index.constant 4095 : index
    %grain = index.constant 4096 : index
    %rounded = index.add %size,%extra : index
    %chunks = index.div %rounded,%grain : index
    %view = buffer.view %flags[%origin] : buffer -> view<[%chunks]xi32>
    %within = index.cmp ult,%group,%chunks : index
    scf.if %within {
      view.store %total,%view[%group] : i32,view<[%chunks]xi32>
    }
  }
  kernel.return
}
"""
    )
    return init + verify


def copy_kernel(max_size=134217728):
    return (
        f"kernel.def @fixture.context_gpu.copy(%size:index) {{\n{config(256, max_size)}}} launch(%size:index,%source:buffer,%target:buffer) {{\n"
        + """  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %threads = index.constant 256 : index
  %base = index.mul %group,%threads : index
  %i = index.add %base,%lane : index
  %valid = index.cmp ult,%i,%size : index
  scf.if %valid {
    %origin = index.constant 0 : offset
    %a = buffer.view %source[%origin] : buffer -> view<[%size]xi16>
    %b = buffer.view %target[%origin] : buffer -> view<[%size]xi16>
    %v = view.load %a[%i] : view<[%size]xi16> -> i16
    view.store %v,%b[%i] : i16,view<[%size]xi16>
  }
  kernel.return
}
"""
    )


def owner_shapes(case):
    shape = [
        ("eowner", case["epoch_size"], "i32", "-77"),
        ("mowner", case["maps"] + 2, "i32", "-77"),
        ("qowner", case["query_size"] + 2, "f32", "nan"),
        ("wowner", case["worksize"] + 2, "f32", "nan"),
        ("owner", case["outsize"] + 2, "f32", "-991.0"),
    ]
    if case["sinks"]:
        shape.append(("sinks", case["sinks"]["elements"] + 4, "f32", "nan"))
    return shape + [("setup_flag_owner", case["chunks"] + 2, "i32", "-77")]


def small_kernel(
    qh, query_symbol, query_offset=0, h=128, epoch_size=12, sinks=None, symbol=None
):
    width = qh * h
    # Sizes, count/base and map geometry are runtime launch inputs, shared by cases.
    sizes = "%ms:index,%ws:index,%os:index,%fs:index,%count:i32,%position:i32,%unused:i32,%pages:index,%blocks:index,%query_words:index"
    if sinks:
        sizes += ",%sink_words:index"
    buffers = "%eowner:buffer,%mowner:buffer,%qowner:buffer,%wowner:buffer,%owner:buffer,%setup_flag_owner:buffer"
    if sinks:
        buffers += ",%sinks:buffer"
    text = (
        f"kernel.def @fixture.context_gpu.small_q{qh}(%size:index) {{\n{config(256)}}} launch(%size:index,{sizes},{buffers}) {{\n"
        + """  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %threads = index.constant 256 : index
  %base = index.mul %group,%threads : index
  %i = index.add %base,%lane : index
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %negative = scalar.constant -77 : i32
  %zi = scalar.constant 0 : i32
  %nan = scalar.constant 2143289344 : i32
  %out_poison = scalar.constant -991.0 : f32
"""
    )
    bodies = {
        "eowner": """%four = index.constant 4 : index
%five = index.constant 5 : index
%six = index.constant 6 : index
%seven = index.constant 7 : index
%nine = index.constant 9 : index
%ge = index.cmp uge,%i,%four : index
%lt = index.cmp ult,%i,%nine : index
%inside = scalar.andi %ge,%lt : i1
%is_count = index.cmp eq,%i,%four : index
%is_position = index.cmp eq,%i,%five : index
%is_unused = index.cmp eq,%i,%six : index
%tail = scf.select %is_unused,%unused,%zi : i32
%packet0 = scf.select %is_position,%position,%tail : i32
%packet = scf.select %is_count,%count,%packet0 : i32
%value = scf.select %inside,%packet,%negative : i32
""",
        "mowner": """%start = index.constant 513 : index
%end = index.add %start,%pages : index
%ge = index.cmp uge,%i,%start : index
%lt = index.cmp ult,%i,%end : index
%inside = scalar.andi %ge,%lt : i1
%value = scf.if %inside -> (i32) {
  %page = index.sub %i,%start : index
  %page32 = index.cast %page : index to i32
  %blocks32 = index.cast %blocks : index to i32
  %five = scalar.constant 5 : i32
  %seven = scalar.constant 7 : i32
  %a = scalar.muli %page32,%five : i32
  %b = scalar.addi %a,%seven : i32
  %p = scalar.remui %b,%blocks32 : i32
  scf.yield %p : i32
} else { scf.yield %negative : i32 }
""",
        "qowner": f"""%end = index.add %query_words,%one : index
%ge = index.cmp uge,%i,%one : index
%lt = index.cmp ult,%i,%end : index
%inside = scalar.andi %ge,%lt : i1
%value = scf.if %inside -> (i32) {{
  %raw = index.sub %i,%one : index
  %at = index.assume %raw [range(%raw, 0, {width-1})] : index
  %bank = global.load @{query_symbol} : buffer
  %source = buffer.view %bank[%origin] : buffer -> view<{width}xi32>
  %v = view.load %source[%at] : view<{width}xi32> -> i32
  scf.yield %v : i32
}} else {{ scf.yield %nan : i32 }}
""",
        "wowner": "%value = scalar.constant 2143289344 : i32\n",
        "owner": "%value = scalar.bitcast %out_poison : f32 to i32\n",
        "setup_flag_owner": "%value = scalar.constant -77 : i32\n",
    }
    if query_offset or h != 128 or epoch_size != 12 or sinks:
        # The view handed to the subject begins after the owner guard. Raw
        # decode-state adds its own nonzero byte origin inside that view.
        # Keep a fixed copy range and select poison for no-work queries: a
        # zero-length range here stalls pinned branch-fact canonicalization.
        bodies["qowner"] = (
            bodies["qowner"]
            .replace(
                "%end = index.add %query_words,%one : index\n%ge = index.cmp uge,%i,%one : index",
                f"%query_start = index.constant {query_offset+1} : index\n%query_width = index.constant {width} : index\n%end = index.add %query_width,%query_start : index\n%ge = index.cmp uge,%i,%query_start : index",
            )
            .replace(
                "%raw = index.sub %i,%one : index",
                "%raw = index.sub %i,%query_start : index",
            )
            .replace(
                "scf.yield %v : i32",
                "%enabled = index.cmp ne,%query_words,%zero : index\n%chosen = scf.select %enabled,%v,%nan : i32\nscf.yield %chosen : i32",
            )
        )
    bodies["eowner"] = bodies["eowner"].replace(
        "%nine = index.constant 9",
        f"%nine = index.constant {9 if epoch_size == 12 else 6}",
    )
    if sinks:
        elements = sinks["elements"]
        origin = sinks["origin"]
        bodies["sinks"] = f"""%sink_start = index.constant {origin} : index
%sink_end = index.constant {origin+elements} : index
%sink_ge = index.cmp uge,%i,%sink_start : index
%sink_lt = index.cmp ult,%i,%sink_end : index
%sink_inside = scalar.andi %sink_ge,%sink_lt : i1
%value = scf.if %sink_inside -> (i32) {{
  %raw = index.sub %i,%sink_start : index
  %at = index.assume %raw [range(%raw, 0, {elements-1})] : index
  %bank = global.load @{sinks['symbol']} : buffer
  %source = buffer.view %bank[%origin] : buffer -> view<{elements}xi32>
  %v = view.load %source[%at] : view<{elements}xi32> -> i32
  %enabled = index.cmp ne,%sink_words,%zero : index
  %chosen = scf.select %enabled,%v,%nan : i32
  scf.yield %chosen : i32
}} else {{ scf.yield %nan : i32 }}
"""
    shapes = [
        ("eowner", str(epoch_size)),
        ("mowner", "%ms"),
        ("qowner", str(width + query_offset + 2)),
        ("wowner", "%ws"),
        ("owner", "%os"),
        ("setup_flag_owner", "%fs"),
    ]
    if sinks:
        shapes.append(("sinks", str(sinks["elements"] + 4)))
    for name, size in shapes:
        if not size.startswith("%"):
            text += f"  %{name}_size = index.constant {size} : index\n"
            bound = f"%{name}_size"
        else:
            bound = size
        text += (
            f"  %{name}_valid = index.cmp ult,%i,{bound} : index\n  scf.if %{name}_valid {{\n"
            + indent(bodies[name], 4)
        )
        shape = size if not size.startswith("%") else "[" + size + "]"
        text += f"    %view = buffer.view %{name}[%origin] : buffer -> view<{shape}xi32>\n    view.store %value,%view[%i] : i32,view<{shape}xi32>\n  }}\n"
    if query_offset:
        text = text.replace(f"small_q{qh}", f"small_q{qh}_offset{query_offset}")
    if symbol:
        old = f"small_q{qh}" + (f"_offset{query_offset}" if query_offset else "")
        text = text.replace(old, symbol)
    return text + "  kernel.return\n}\n"


def rodata(name, payload):
    return f'global.rodata.def @{name} = bytes("{payload.hex()}")\n'


def migrate(text, cases, key, value, bridge=False):
    # Index owned emitted definitions once; don't rescan/copy the entire large
    # fixture module for every arm during CPU generation.
    definitions = {}
    for match in re.finditer(
        r"^(func.def|command.def|check.scenario) @([^\s(]+)[^\n]*\n.*?^\}",
        text,
        re.M | re.S,
    ):
        identity = (match[1], match[2])
        assert identity not in definitions, identity
        definitions[identity] = match[0]
    extra = [copy_kernel()]
    pages = [-1] * (129 * 128)
    for blocks in range(1, 129):
        if math.gcd(5, blocks) == 1:
            for logical in range(blocks):
                pages[blocks * 128 + (logical * 5 + 7) % blocks] = logical
    extra.append(rodata("fixture.context_gpu.pages", struct.pack("<16512i", *pages)))
    geometries = set()
    banks = set()
    queries = {}
    bridge_patterns = set()
    rewrites = {}
    for case in cases:
        n = case["name"]
        kh = case["kh"]
        h = case["head_size"]
        padding = case["row_padding"]
        layer = case["cache_layer"]
        prefix = case.get("cache_prefix", PREFIX)
        cache = cache_symbol(kh, h, padding, layer, prefix=prefix)
        qh = case["qh"]
        physical = case["P"] or case["C"]
        assert physical <= MAX_TOKENS and (not case["P"] or case["P"] % 64 == 0)
        case["halves"] = (
            prefix + 2 * max(2, layer + 1) * physical * (kh * h + padding) + 8
        )
        case["chunks"] = (case["halves"] + CHUNK - 1) // CHUNK
        if (kh, h) not in banks:
            banks.add((kh, h))
            symbol = f"fixture.context_gpu.k{kh}h{h}"
            extra.append(
                rodata(
                    symbol + ".keys",
                    b"".join(
                        struct.pack("<e", key(t, head, d))
                        for t in range(17)
                        for head in range(kh)
                        for d in range(h)
                    ),
                )
            )
            extra.append(
                rodata(
                    symbol + ".values",
                    b"".join(
                        struct.pack("<e", value(t, head) + (d % 7) / 32)
                        for t in range(13)
                        for head in range(kh)
                        for d in range(h)
                    ),
                )
            )
            extra.append(
                rodata(
                    symbol + ".lane_zero",
                    b"".join(
                        struct.pack("<e", key(t, head, 0))
                        for t in range(MAX_TOKENS)
                        for head in range(kh)
                    ),
                )
            )
        geometry = (kh, h, padding, layer, prefix)
        if geometry not in geometries:
            geometries.add(geometry)
            extra.append(cache_kernels(kh, h, padding, layer, prefix=prefix))
        query_offset = case["query_offset"]
        sinks = case["sinks"]
        query_geometry = (
            qh,
            query_offset,
            h,
            case["epoch_size"],
            (sinks["elements"], sinks["origin"], sinks["values"]) if sinks else None,
        )
        if query_geometry not in queries:
            small_symbol = f"small_q{qh}" + (
                f"_offset{query_offset}" if query_offset else ""
            )
            if case["advanced"]:
                small_symbol += f"_layout{len(queries)}"
            queries[query_geometry] = small_symbol
            extra.append(
                small_kernel(
                    qh,
                    n + ".query",
                    query_offset,
                    h,
                    case["epoch_size"],
                    dict(sinks, symbol=n + ".sinks") if sinks else None,
                    small_symbol,
                )
            )
        small_symbol = queries[query_geometry]
        bridge_pattern = (
            h,
            bool(padding),
            layer,
            case["epoch_size"],
            bool(sinks and sinks["seed"]),
            case["dirty"],
            bool(case["P"]),
        )
        advanced_bridge = bridge_pattern not in bridge_patterns
        bridge_patterns.add(bridge_pattern)
        init = definitions[("func.def", n + ".init")]
        metadata = init.replace(f"@{n}.init", f"@{n}.gpu_metadata", 1).replace(
            ",%cache:buffer", ""
        )
        metadata = re.sub(
            r"  %length = .*?\n  scf.for %token = .*?\n  \}\n", "", metadata, flags=re.S
        )
        assert "%cache" not in metadata
        extra.append(metadata)
        for arm in case["arms"]:
            scenario = definitions[("check.scenario", n + "." + arm + ".case")]
            if (
                bridge
                and not case["advanced"]
                and (
                    n
                    not in {
                        "context_small128",
                        "context_dirty_small128",
                        "context_dense",
                        "context_negative_count",
                        "context_kh4",
                        "context_parity_gqa6_tail",
                        "context_small128_pool",
                        "context_state_one",
                        "context_state_dirty",
                        "context_state_two33",
                        "context_state_negative_count",
                    }
                    or arm != ("state" if query_offset else "selected")
                )
            ):
                continue
            if bridge and case["advanced"]:
                bridge_arm = next(
                    (x for x in ("selected", "grouped", "state") if x in case["arms"]),
                    case["arms"][0],
                )
                if not advanced_bridge or arm != bridge_arm:
                    continue
            command = definitions[("command.def", n + "." + arm)]
            expected = definitions[("func.def", n + ".expected_" + arm)]
            shape = owner_shapes(case)
            # This adapter owns the context generator's exact setup schema.
            # A changed source recipe must fail rather than silently inherit
            # a now-incorrect device initializer or poison contract.
            assert (
                f"%cache = check.generate.fill value(nan) : tensor<{case['halves']}xf16>"
                in scenario
            )
            for role, size, typ, fill in shape[:-1]:
                assert (
                    f"%{role} = check.generate.fill value({fill}) : tensor<{size}x{typ}>"
                    in scenario
                )
            # sinks is already an original subject binding, unlike owner aliases.
            added_shape = [item for item in shape if item[0] != "sinks"]
            added_owners = ",".join("%" + role for role, *_ in added_shape)
            owner_params = ",".join("%" + role + ":buffer" for role, *_ in added_shape)
            owner_types = ",".join(
                f"tensor<{size}x{typ}>" for _, size, typ, _ in added_shape
            )
            # Dirty expected cache writes are checked by independent packed state.
            appended = []
            for match in re.finditer(
                r"%b(\d+) = index.constant (-?\d+) : index\n  %c\1 = scalar.constant -?\d+ : i32\n  %a\1 = scalar.constant (true|false) : i1",
                expected,
            ):
                if match[3] == "true":
                    appended.append(int(match[2]))
            assert len(appended) <= 2 and all(0 <= t < case["C"] for t in appended)
            appended += [MAX_TOKENS] * (2 - len(appended))
            if not bridge:
                command = command.replace(",%cache:buffer", "", 1)
                expected = expected.replace(",%cache:buffer", "", 1)
                expected = re.sub(
                    r"func.call @"
                    + re.escape(n)
                    + r"\.step\((%b\d+),(%c\d+),%a\d+,%epoch,%cache\) : \(index,i32,i1,buffer,buffer\)",
                    r"func.call @" + n + r".epoch(\1,\2,%epoch) : (index,i32,buffer)",
                    expected,
                )
            command = command.replace(f"@{n}.{arm}()", f"@{n}.gpu_{arm}()", 1)
            expected = expected.replace(
                f"@{n}.expected_{arm}(", f"@{n}.gpu_expected_{arm}(", 1
            )
            suffix = ",%setup_flags:buffer," + owner_params
            if bridge:
                suffix += ",%setup_reference:buffer"
            command = command.replace(") {\n", suffix + ") {\n", 1)
            expected = expected.replace(") {\n", suffix + ") {\n", 1)
            if bridge:
                command = command.replace("%cache:buffer", "%setup_export:buffer", 1)
            constants = {
                "size": case["halves"],
                "physical": physical,
                "pool": case["P"],
                "blocks": max(1, case["P"] // 64),
                "inverse": pow(5, -1, case["P"] // 64) if case["P"] else 0,
                "length": case["initial_length"],
                "append1": appended[0],
                "append2": appended[1],
            }
            setup = "".join(
                f"  %setup_{role} = index.constant {v} : index\n"
                for role, v in constants.items()
            )
            setup += f"  %setup_bytes = index.constant {case['halves']*2} : offset\n  %cache = buffer.alloca<global> align(256) %setup_bytes : buffer\n"
            small = {
                "ms": case["maps"] + 2,
                "ws": case["worksize"] + 2,
                "os": case["outsize"] + 2,
                "fs": case["chunks"] + 2,
                "pages": (case["C"] + 63) // 64 if case["P"] else 0,
                "query_words": (
                    case["width"]
                    if case["count"] == 1 and 0 <= case["position"] < case["C"]
                    else 0
                ),
            }
            small["max"] = max(
                case["epoch_size"],
                case["query_size"] + 2,
                (sinks["elements"] + 4 if sinks else 0),
                *small.values(),
            )
            setup += "".join(
                f"  %setup_{role} = index.constant {v} : index\n"
                for role, v in small.items()
            )
            setup += f"  %setup_count = scalar.constant {case['count']} : i32\n  %setup_position = scalar.constant {case['position']} : i32\n  %setup_unused = scalar.constant {2047 if n=='context_parity_gqa3_legacy_short' else 0} : i32\n"
            sink_arg = ""
            sink_type = ""
            launch_owners = ",".join(
                "%" + role for role, *_ in shape if role != "sinks"
            )
            if sinks:
                setup += f"  %setup_sink_words = index.constant {sinks['elements'] if sinks['seed'] else 0} : index\n"
                sink_arg = ",%setup_sink_words"
                sink_type = ",index"
                launch_owners += ",%sinks"
            setup += f"  kernel.launch @fixture.context_gpu.{small_symbol}[%setup_max](%setup_max,%setup_ms,%setup_ws,%setup_os,%setup_fs,%setup_count,%setup_position,%setup_unused,%setup_pages,%setup_blocks,%setup_query_words{sink_arg},{launch_owners}) : [index](index,index,index,index,index,i32,i32,i32,index,index,index{sink_type},buffer,buffer,buffer,buffer,buffer,buffer{",buffer" if sinks else ""})\n"
            cache_args = ",".join(
                "%setup_" + role
                for role in ["size", "physical", "pool", "blocks", "inverse", "length"]
            )
            setup += f"  kernel.launch @{cache}.initialize[%setup_size]({cache_args},%cache) : [index](index,index,index,index,index,index,buffer)\n"
            command = command.replace(") {\n", ") {\n" + setup, 1)
            ending = f"  kernel.launch @{cache}.verify[%setup_size]({cache_args},%setup_append1,%setup_append2,%cache,%setup_flags) : [index](index,index,index,index,index,index,index,index,buffer,buffer)\n"
            if bridge:
                ending += "  kernel.launch @fixture.context_gpu.copy[%setup_size](%setup_size,%cache,%setup_export) : [index](index,buffer,buffer)\n"
            command = command.replace("  command.return", ending + "  command.return")
            oracle = "  %setup_origin = index.constant 0 : offset\n"
            if bridge:
                # Expected export starts from the independently host-seeded
                # reference, then the original oracle applies dirty updates.
                oracle += f"  %setup_copy_bytes = index.constant {case['halves']*2} : offset\n  buffer.copy %setup_reference[%setup_origin],%cache[%setup_origin],%setup_copy_bytes\n"
            if not bridge:
                for role, size, typ, fill in shape:
                    oracle += f"  %setup_{role}_bytes = index.constant {size*4} : offset\n  %setup_{role}_fill = scalar.constant {fill} : {typ}\n  buffer.fill %setup_{role}_fill,%{role}[%setup_origin],%setup_{role}_bytes : {typ}\n"
                oracle += f"  func.call @{n}.gpu_metadata(%epoch,%map,%q) : (buffer,buffer,buffer)\n"
                if sinks and sinks["seed"]:
                    oracle += f"  func.call @{n}.sink_init(%sinks) : (buffer)\n"
            oracle += f"  %setup_flag_bytes = index.constant {case['chunks']*4} : offset\n  %setup_zero = scalar.constant 0 : i32\n  buffer.fill %setup_zero,%setup_flags[%setup_origin],%setup_flag_bytes : i32\n"
            expected = expected.replace(") {\n", ") {\n" + oracle, 1)
            case_text = scenario
            if bridge:
                # A missing or partial export must not pass because its host
                # destination already contains the right cache contents.
                case_text = case_text.replace(
                    "    check.compare<",
                    f"    %setup_export = check.generate.fill value(-123.0) : tensor<{case['halves']}xf16>\n    check.compare<",
                    1,
                )
            if not bridge:
                case_text = re.sub(
                    r"    %cache = check.generate.fill[^\n]+\n", "", case_text
                )
                case_text = re.sub(
                    r"    check.generate<@" + re.escape(n) + r"\.init>[^\n]+\n",
                    "",
                    case_text,
                )
                if sinks:
                    case_text = re.sub(
                        r"    check.generate<@"
                        + re.escape(n)
                        + r"\.sink_init>[^\n]+\n",
                        "",
                        case_text,
                    )
                case_text = case_text.replace(",%cache", "").replace(
                    f",tensor<{case['halves']}xf16>", ""
                )
                case_text = re.sub(
                    r"check.generate.fill value\([^)]*\)( : tensor<\d+xi32>)",
                    r"check.generate.fill value(-1234567)\1",
                    case_text,
                )
                case_text = re.sub(
                    r"check.generate.fill value\([^)]*\)( : tensor<\d+xf32>)",
                    r"check.generate.fill value(-1234567.0)\1",
                    case_text,
                )
            flags = case["chunks"]
            flags_setup = f'    %setup_flag_owner = check.generate.fill value({"-77" if bridge else "-1234567"}) : tensor<{flags+2}xi32>\n    %setup_flags = check.tensor.view %setup_flag_owner offset(4) : tensor<{flags+2}xi32> -> tensor<{flags}xi32>\n    %setup_flag_prefix = check.tensor.view %setup_flag_owner offset(0) : tensor<{flags+2}xi32> -> tensor<1xi32>\n    %setup_flag_suffix = check.tensor.view %setup_flag_owner offset({(flags+1)*4}) : tensor<{flags+2}xi32> -> tensor<1xi32>\n'
            compare = next(
                line for line in case_text.splitlines() if "check.compare<" in line
            )
            new_compare = compare.replace(
                f"@{n}.{arm},@{n}.expected_{arm}",
                f"@{n}.gpu_{arm},@{n}.gpu_expected_{arm}",
            )
            if bridge:
                new_compare = new_compare.replace(",%cache", ",%setup_export", 1)
            new_compare = new_compare.replace(
                ") : (", ",%setup_flags," + added_owners + ") : (", 1
            ).replace(
                ") -> () {", f",tensor<{flags}xi32>," + owner_types + ") -> () {", 1
            )
            if bridge:
                new_compare = new_compare.replace(") : (", ",%cache) : (", 1).replace(
                    ") -> () {", f",tensor<{case['halves']}xf16>) -> () {{", 1
                )
            case_text = case_text.replace(compare, flags_setup + new_compare)
            flag_check = f"      check.expect.bitwise actual(%setup_flags) expected(%setup_flags) : tensor<{flags}xi32>\n"
            if not bridge:
                cache_check = next(
                    line for line in case_text.splitlines() if "actual(%cache)" in line
                )
                case_text = case_text.replace(cache_check, flag_check.rstrip())
            else:
                case_text = case_text.replace(
                    "actual(%cache) expected(%cache)",
                    "actual(%setup_export) expected(%setup_export)",
                )
                case_text = case_text.replace(
                    "    }\n  }\n  check.return",
                    flag_check + "    }\n  }\n  check.return",
                )
            guard_checks = "      check.expect.bitwise actual(%setup_flag_prefix) expected(%setup_flag_prefix) : tensor<1xi32>\n      check.expect.bitwise actual(%setup_flag_suffix) expected(%setup_flag_suffix) : tensor<1xi32>\n"
            case_text = case_text.replace(
                "    }\n  }\n  check.return",
                guard_checks + "    }\n  }\n  check.return",
            )
            rewrites[scenario] = case_text
            extra.extend([command, expected])

    def rewrite_scenario(match):
        before = match[0]
        return rewrites.get(before, "" if bridge else before)

    text = re.sub(
        r"^check.scenario @[^\n]+\n.*?^\}", rewrite_scenario, text, flags=re.M | re.S
    )
    text = re.sub(r"^check.benchmark[^\n]*\n", "", text, flags=re.M)
    return text + "\n" + "\n".join(extra)
