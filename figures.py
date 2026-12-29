"""Build the report figures from the archived data and a real replay."""
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape
from analyze import read, rows_by_task
from demo import replay
from agents import BASE

ROOT = Path('results')
OUT = Path('figures')
INK, SEA, ORANGE, FAINT = '#132f48', '#007966', '#be542e', '#e1e9ec'
BLUE = '#406493'


class SVG:
    def __init__(self, width, height):
        self.body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                     '<rect width="100%" height="100%" fill="#ffffff"/>']

    def text(self, x, y, value, size=18, color=INK, weight=400, align='start'):
        self.body.append(f'<text x="{x}" y="{y}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(str(value))}</text>')

    def path(self, points, color, width=2):
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
        self.body.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def dot(self, x, y, r, color):
        self.body.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def save(self, name):
        OUT.mkdir(exist_ok=True)
        (OUT/name).write_text('\n'.join(self.body + ['</svg>']), encoding='utf-8')


def routes():
    agent, h = replay(30)
    change = agent.events[0][0]
    three = [max(x for x in h if x[1] < change),
             next(x for x in h if x[1] >= change),
             next(x for x in h if x[1] >= change and len(x[2]) == 10)]
    g = SVG(1080, 356)
    g.text(25, 39, '从绕路到直行', 26, INK, 700)
    g.text(1050, 38, 'Open   /   ECHO   /   seed 30', 18, BLUE, 400, 'end')
    for k, ((_, t, path), label) in enumerate(zip(three, ('沿用旧路', '首次穿门', '走完最短路'))):
        left = 42+355*k
        color = (BLUE, ORANGE, SEA)[k]
        g.text(left-9, 85, f'{label}   ·   {len(path)-1} 步', 21, color, 700)
        def point(i):
            return left+31*(i%10), 120+31*(i//10)
        for i in range(60):
            g.dot(*point(i), 3, '#bdcdd7')
        for i in range(1, 6):
            x, y = point(10*i+4)
            if i != 4:
                g.path([(x+15.5, y-15), (x+15.5, y+15)], INK, 5)
            else:
                for a in (-10, 0, 10):
                    g.dot(x+15.5, y+a, 2.6, '#d6a16d')
        g.path([point(i) for i in path], color, 5)
        for end, name in [(40, 'S'), (49, 'G')]:
            x, y = point(end)
            g.dot(x, y, 12, color)
            g.text(x, y+5, name, 14, 'white', 700, 'middle')
        g.text(left-9, 326, f'回合结束于第 {t:,} 步', 18, INK)
    g.save('routes.svg')


def comparison():
    table = rows_by_task(read(ROOT, 'runs.csv'))
    g = SVG(1040, 622)
    g.text(25, 40, '相同交互预算下的在线效率', 26, INK, 700)
    g.text(27, 76, '每行取该任务均值最高的外部对照。动态任务只计变化后的阶段。', 18, BLUE)
    for x, color, text in [(719, BLUE, '外部对照'), (884, SEA, 'ECHO')]:
        g.dot(x, 70, 7, color)
        g.text(x+16, 76, text, 18, color, 700)
    for n in range(0, 101, 20):
        x = 165+6.1*n
        g.path([(x, 127), (x, 587)], FAINT, 1.5)
        g.text(x, 117, f'{n}%', 16, BLUE, 400, 'middle')
    g.text(824, 117, '对照', 16, BLUE)
    g.text(951, 117, 'ECHO', 16, SEA)
    for i, (name, data) in enumerate(table.items()):
        y = 146 + 42*i
        best = max(BASE, key=lambda m: mean(data[m]))
        b, a = mean(data[best])*100, mean(data['ECHO'])*100
        g.text(26, y+6, name, 19, INK, 700)
        x, z = 165+6.1*b, 165+6.1*a
        g.path([(x,y), (z,y)], '#a5c8c5', 4)
        g.dot(x,y,7,BLUE)
        g.dot(z,y,7,SEA)
        g.text(824, y+6, f'{b:.1f}%', 18, BLUE)
        g.text(951, y+6, f'{a:.1f}%', 18, SEA, 700)
    g.save('comparison.svg')


def curves():
    data = read(ROOT, 'curves.csv')
    g = SVG(1080, 465)
    g.text(25, 40, '开门后，还要多久才能改道？', 26, INK, 700)
    g.text(26, 76, '纵轴为变化后累计在线效率，横轴为变化后的交互步数。每 300 步记录一次。', 18, BLUE)
    series = [('NoCheck', '#725496'), ('OnPath', ORANGE), ('Dyna+Low', BLUE), ('ECHO', SEA)]
    for i, (m, color) in enumerate(series):
        x = 312+185*i
        g.path([(x,110), (x+22,110)],color,4)
        g.text(x+32,116,m,17,color,700)
    for left, task, label in [(78, 'Open', '固定门位'), (610, 'Shift', '变化门位')]:
        g.text(left, 154, label, 19, INK, 700)
        for p in (0, 25, 50, 75, 100):
            y = 407 - p*2.24
            g.path([(left,y),(left+422,y)],FAINT,1.5)
            g.text(left-10, y+5, f'{p}%', 16, BLUE, 400, 'end')
        for step in (300, 1200, 2100, 3000):
            g.text(left+(step-300)*422/2700, 438, step, 16, BLUE, 400, 'middle')
        for m, color in series:
            points = []
            for step in range(300,3001,300):
                vals = [int(r['credit'])/step for r in data if r['task']==task and
                        r['phase']=='2' and r['agent']==m and int(r['step'])==step]
                assert len(vals)==30
                points.append((left+(step-300)*422/2700, 407-224*mean(vals)))
            g.path(points,color,4)
            for x,y in points:
                g.dot(x,y,4,color)
    g.save('curves.svg')


if __name__ == '__main__':
    routes()
    comparison()
    curves()
