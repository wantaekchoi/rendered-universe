"""영상 자막은 웹페이지의 문장을 그대로 쓴다. <span data-cap="시작초-끝초"> 로 감싼 문장이 그 시각의 자막이다.
  python captions.py blackhole     자막 목록
  python captions.py --test"""
import html, pathlib, re, sys


def parse(page):
    """[(시작, 끝, [문장, ...])]. 시각이 같은 문장은 함께 나온다. 괄호로 병기한 영어는 뺀다"""
    if page.count('data-cap=') != len(found := re.findall(r'<span data-cap="([\d.]+)-([\d.]+)">(.*?)</span>', page, re.S)): raise ValueError('시각을 잘못 적은 data-cap 이 있다')
    out = {}
    for a, b, s in found: out.setdefault((float(a), float(b)), []).append(re.sub(r'\([A-Za-z][^)]*\)', '', html.unescape(re.sub(r'<[^>]+>', '', s))).strip())
    out = [(a, b, s) for (a, b), s in sorted(out.items())]
    for (a, b, s), n in zip(out, out[1:] + [(1e9,)]):
        if not a < b <= n[0]: raise ValueError(f'자막 시각이 겹친다: {s}')
    return out


def load(name): return parse((pathlib.Path(__file__).parent / name / 'index.html').read_text('utf8'))


def wrap(text, width, size):
    """띄어쓰기에서 줄을 바꾼다. size(글): 글의 너비"""
    lines = ['']
    for w in text.split():
        t = f'{lines[-1]} {w}'.strip()
        if size(t) <= width or not lines[-1]: lines[-1] = t
        else: lines.append(w)
    return '\n'.join(lines)


if __name__ == '__main__':
    if sys.argv[1] == '--test':
        p = '<p>앞 <span data-cap="3-5.5">한 <b>화소</b>(pixel)입니다.</span> <span data-cap="0.5-3">먼저</span> <span data-cap="3-5.5">둘째(a = 0)</span></p>'
        assert parse(p) == [(.5, 3., ['먼저']), (3., 5.5, ['한 화소입니다.', '둘째(a = 0)'])] or parse(p)[1][2][1] == '둘째'
        for bad in ('<span data-cap="1-3">가</span><span data-cap="2-4">나</span>', '<span data-cap="1~3">가</span>'):
            try: parse(bad)
            except ValueError: continue
            raise AssertionError(bad)
        assert wrap('가나 다라 마바', 5, len) == '가나 다라\n마바'; print('통과')
    else:
        for a, b, s in load(sys.argv[1]): print(f'{a:5.1f}-{b:<5.1f}', ' '.join(s))
