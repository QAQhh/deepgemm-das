"""Check MQA source groups and includes without importing torch or running setup."""
import ast
import glob
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
SHARED = Path('csrc/arch/gfx936_gfx938_shared/mqa_logits')
FP8 = Path('csrc/arch/gfx938/mqa_logits')
PUBLIC = Path('csrc/include/mqa_logits')
ENTRY = Path('csrc/arch/wrapper/mqa_logits_dispatch.cu')


def load_build_config(root=ROOT):
    """Execute only setup's source-selection definitions, with no build side effects."""
    names = {
        'COMMON_SOURCES', 'WRAPPER_SOURCES', 'GFX936_GFX938_SHARED_SOURCES', 'GFX936_SOURCES',
        'GFX938_SOURCES', 'GFX92a_SOURCES', 'SOURCE_SCAN_PATTERNS',
        'SOURCE_GROUP_ORDER', 'SOURCE_GROUPS', 'SOURCE_GROUP_ARCHS',
        'SOURCE_EXCLUDED_ARCHS', '_SOURCE_ARCHS_BY_PATH', '_SOURCE_GROUP_BY_PATH',
        '_ACTIVE_SOURCE_ARCHS', 'BUILD_ONLY_W8A16_SOURCES', 'BUILD_ONLY_W4A8_MASKED_SOURCES',
    }
    functions = {
        '_normalize_source_path', '_source_path_variants', '_append_unique',
        '_validate_source_groups', '_active_kernel_archs', '_validate_requested_archs',
        '_resolve_group_archs', '_resolve_source_archs', '_remember_source_group',
        '_build_op_sources_and_archs', '_get_source_archs', '_get_source_group',
        '_get_rocm_arch_flags_for_archs',
    }
    tree = ast.parse((root / 'setup.py').read_text())
    # MQA inherits the actual deepgemm.op defaults, with no per-source override.
    extension = next(node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == 'get_extensions')
    device_flags = next(ast.literal_eval(node.value)['nvcc'] for node in ast.walk(extension)
                        if isinstance(node, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id == 'extra_compile_args'
                            for target in node.targets))
    assert '-support-768-vgprs=true' in device_flags
    assert '-support-768-vgprs=false' not in device_flags
    assert '-enable-num-vgprs-512=true' not in device_flags
    assert not any(isinstance(node, ast.Name) and node.id == '_get_mqa_logits_device_flags'
                   or isinstance(node, ast.FunctionDef) and node.name == '_get_mqa_logits_device_flags'
                   for node in ast.walk(tree))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id in names for target in targets):
                selected.append(node)
    tree.body = selected
    namespace = dict(os=os, glob=glob, Dict=Dict, List=List, Optional=Optional, Sequence=Sequence,
                     default_device_flags=device_flags)
    exec(compile(tree, str(root / 'setup.py'), 'exec'), namespace)
    return namespace


def implementation_sources(root=ROOT):
    return {p.relative_to(root).as_posix() for folder in (SHARED, FP8)
            for p in (root / folder).rglob('*.cu')} | {ENTRY.as_posix()}


def check(root=ROOT):
    root = root.resolve()
    config = load_build_config(root)
    previous = Path.cwd()
    try:
        os.chdir(str(root))
        config['_validate_source_groups']()
        implementations = implementation_sources(root)
        assert len(implementations) == 7, implementations
        configurations = []
        for archs in (['gfx936'], ['gfx938'], ['gfx936', 'gfx938'], ['gfx92a']):
            sources = config['_build_op_sources_and_archs'](False, False, archs)['sources']
            selected = {config['_normalize_source_path'](p) for p in sources} & implementations
            expected = {ENTRY.as_posix()}
            if any(arch in ('gfx936', 'gfx938') for arch in archs):
                expected |= {p for p in implementations if p.startswith(SHARED.as_posix() + '/')}
            if 'gfx938' in archs:
                expected |= {p for p in implementations if p.startswith(FP8.as_posix() + '/')}
            assert selected == expected, (archs, selected, expected)
            for source in selected:
                compiled_archs = config['_get_source_archs'](source)
                if source.startswith(FP8.as_posix() + '/'):
                    assert compiled_archs == ['gfx938'], (source, compiled_archs)
                if source != ENTRY.as_posix():
                    assert set(compiled_archs) <= {'gfx936', 'gfx938'}
                    flags = config['default_device_flags'] + config['_get_rocm_arch_flags_for_archs'](compiled_archs)
                    assert '-support-768-vgprs=true' in flags
                    assert '-enable-num-vgprs-512=true' not in flags
            configurations.append((archs, len(selected)))
        for only_w8a16, only_w4a8 in ((True, False), (False, True)):
            sources = config['_build_op_sources_and_archs'](only_w8a16, only_w4a8, ['gfx938'])['sources']
            assert not ({config['_normalize_source_path'](p) for p in sources} & implementations)
        files = [root / ENTRY] + [p for folder in (SHARED, FP8, PUBLIC)
                                  for p in (root / folder).rglob('*') if p.is_file()]
        edges = 0
        for source in files:
            text = source.read_text()
            assert 'namespace lightop' not in text and 'namespace at::native' not in text, source
            for include in re.findall(r'^#include "([^"]+)"', text, flags=re.M):
                candidates = [source.parent / include, root / 'csrc/include' / include]
                assert any(p.is_file() for p in candidates), (source, include)
                edges += 1
            if source.suffix == '.cu':
                assert '__global__' not in text, source
        for source in (root / PUBLIC).rglob('*'):
            if source.is_file():
                assert 'matrix_load_' not in source.read_text(), source
        print('MQA_BUILD_OK {} translation units, {} include edges, configurations {}'.format(
            len(implementations), edges, configurations))
        return config
    finally:
        os.chdir(str(previous))


if __name__ == '__main__':
    check()
