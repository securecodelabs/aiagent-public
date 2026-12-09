#!/usr/bin/env python3
"""Collect upstream Go dependency notices; --check verifies committed copies."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def go(*args):
    return subprocess.check_output(['go', *args], cwd=ROOT, text=True, encoding='utf-8')


def json_stream(text):
    decoder = json.JSONDecoder()
    offset = 0
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset == len(text):
            break
        item, offset = decoder.raw_decode(text, offset)
        yield item


def generate():
    fallbacks = json.loads((ROOT / 'scripts/dependency-license-sources.json').read_text(encoding='utf-8'))
    modules = {}
    for package in json_stream(go('list', '-deps', '-test', '-json', './...')):
        module = package.get('Module')
        if module and not module.get('Main'):
            if module.get('Replace'):
                raise SystemExit('Review replaced modules before collecting their licenses')
            modules[module['Path']] = module
    entries, sections = [], []
    modules['Go runtime'] = {'Path': 'Go runtime', 'Version': go('env', 'GOVERSION').strip(), 'Dir': go('env', 'GOROOT').strip()}
    for name, module in sorted(modules.items()):
        directory = Path(module['Dir'])
        notices = [p for p in directory.iterdir() if p.is_file() and p.name.upper().startswith(('LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'COPYRIGHT', 'PATENTS'))]
        source = None
        if not any(p.name.upper().startswith(('LICENSE', 'LICENCE', 'COPYING')) for p in notices) and name in fallbacks:
            fallback = fallbacks[name]
            if fallback['version'] != module['Version']:
                raise SystemExit(f'Update upstream license provenance for {name} {module["Version"]}')
            directory = (ROOT / fallback['directory']).resolve()
            if not directory.is_relative_to(ROOT / 'third_party/go/upstream'):
                raise SystemExit('Upstream notice path must stay inside third_party/go/upstream')
            notices.extend(p for p in directory.iterdir() if p.is_file())
            source = fallback['source']
        if not any(p.name.upper().startswith(('LICENSE', 'LICENCE', 'COPYING')) for p in notices):
            raise SystemExit(f'Missing upstream license for {name}; manual review required')
        files = []
        for path in sorted(notices):
            data = path.read_bytes()
            body = '\n'.join(line.rstrip() for line in data.decode('utf-8-sig').splitlines())
            files.append({'file': path.name, 'sha256': hashlib.sha256(data).hexdigest()})
            sections.append(f'\n{"=" * 72}\n{name} {module["Version"]}\n{path.name}\n\n{body.rstrip()}\n')
        entry = {'module': name, 'version': module['Version'], 'notices': files}
        if source:
            entry['upstream_source'] = source
        entries.append(entry)
    return {
        'DEPENDENCIES.json': json.dumps(entries, indent=2, ensure_ascii=False) + '\n',
        'MODULE_LICENSES.txt': 'Upstream Go dependency notices. Original terms are reproduced below.\n' + ''.join(sections),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    output = ROOT / 'third_party/go'
    expected = generate()
    for name, content in expected.items():
        path = output / name
        if args.check:
            if not path.exists() or path.read_text(encoding='utf-8') != content:
                raise SystemExit(f'{path.relative_to(ROOT)} is stale; run scripts/dependency-licenses.py')
        else:
            output.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8', newline='\n')
    print('Dependency notices verified' if args.check else 'Dependency notices generated')


if __name__ == '__main__':
    main()
