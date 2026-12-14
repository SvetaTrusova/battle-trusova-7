"""SA + Tabu Search, вариант 7. Трусова С. В., К3340."""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(local_share=0.2, cycles=8, tabu_size=12, tabu_radius=0.035,
                step_start=0.18, step_end=1e-7, cooling=1e-12,
                temperature_scale=0.1, candidates=8)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.best_path = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.best_path.append(x.copy())
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots, "best_path": self.best_path}




def allowed(z, zones, radius):
    """Запретные круги в нормированных координатах."""
    return not zones or all(np.linalg.norm(z - c) >= radius for c in zones)


def search(B, rng, p, mode):
    span = B.hi - B.lo
    zones = []
    def evaluate(z):
        return B.eval(B.lo + span * z)
    def start():
        for _ in range(64):
            z = rng.random(2)
            if allowed(z, zones, p['tabu_radius']):
                return z
        zones.clear()
        return rng.random(2)
    # В каждом цикле охлаждение с новой стартовой точки.
    # Последний цикл начинается из глобально лучшей допустимой точки.
    cycles = min(p['cycles'], B.max_nfe)
    for cycle in range(cycles):
        stop = (cycle + 1) * B.max_nfe // cycles
        quota = stop - B.nfe
        if quota <= 0:
            continue
        final = cycle == cycles - 1
        if final and B.best_x is not None:
            z = (B.best_x - B.lo) / span
            zones.clear()
        else:
            z = start()
        value = evaluate(z)
        best_z, best_val = z.copy(), value
        # Масштаб температуры оценивается по пробам, не по известному минимуму.
        diffs = []
        for _ in range(min(12, stop - B.nfe)):
            q = np.clip(z + rng.normal(0, p['step_start'], 2), 0, 1)
            if not allowed(q, zones, p['tabu_radius']):
                continue
            v = evaluate(q)
            diffs.append(abs(v - value))
            if v < best_val:
                best_z, best_val = q.copy(), v
        z, value = best_z.copy(), best_val
        t0 = max(1e-15, float(np.median(diffs)) * p['temperature_scale']) if diffs else 1.0
        begin = B.nfe
        if cycle in (0, cycles // 2, cycles - 1):
            B.snap(f'цикл {cycle+1}', [B.lo + span*z])
        if cycle == 0 or final:
            B.stage(('SA + Tabu' if mode == 'hybrid' else mode) if not final else 'финальный цикл')
        while B.nfe < stop:
            progress = (B.nfe - begin) / max(1, stop - begin - 1)
            step = p['step_start'] * (p['step_end']/p['step_start'])**progress
            temperature = t0 * p['cooling']**progress
            count = min(p['candidates'] if mode == 'tabu' else 1, stop-B.nfe)
            trials = []
            for _ in range(count):
                for attempt in range(32):
                    q = np.clip(z + rng.normal(0, step, 2), 0, 1)
                    if allowed(q, zones, p['tabu_radius']):
                        break
                else:
                    # Если окрестность полностью закрыта, снимаем самый старый запрет.
                    if zones:
                        zones.pop(0)
                    q = start()
                v = evaluate(q)
                trials.append((v, q))
                if v < best_val:
                    best_val, best_z = v, q.copy()
            v, q = min(trials, key=lambda item: item[0])
            if mode == 'tabu' or v <= value or rng.random() < np.exp(-min(745., (v-value)/temperature)):
                z, value = q, v
        if mode != 'sa' and not final:
            zones.append(best_z.copy())
            zones = zones[-p['tabu_size']:]
    if B.best_x is not None:
        B.snap('результат', [B.best_x])


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    if max_nfe < 1:
        raise ValueError('max_nfe must be positive')
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    # Совместимость с неизменённым demo.py преподавателя.
    mode = p.get('mode') or ('sa' if p['local_share'] == 0 else 'tabu' if p['local_share'] >= .95 else 'hybrid')
    search(B, rng, p, mode)
    return B.result()
