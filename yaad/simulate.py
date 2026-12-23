"""A month of plausible home events for demo reports (clearly labelled simulated in the PDF).

    python3 -m yaad.simulate out.db [--days 35] [--end YYYY-MM-DD]

Shape (made up, not clinical): repeats rise slowly over the month, questions cluster in the late afternoon
(sundowning), a few 'who is this' about family, lost spectacles/keys/pill box, some wake misfires.
"""
from __future__ import annotations

import datetime as dt
import random
import sys

from .memory import Memory

PATIENT = {"name": "Shanti Devi (demo)", "address_as": "মা", "language": "bn", "ai_name": "Mon", "wake_names": ["Maa", "Dida"],
           "family": {"Rahul": "son, lives in Pune", "Meena": "daughter-in-law", "Riya": "granddaughter"}}


def run(path, days=35, end=None, seed=7):
    rnd = random.Random(seed)
    end = end or dt.date.today()
    clock = [0.0]
    m = Memory(path, clock=lambda: clock[0])
    clock[0] = dt.datetime.combine(end - dt.timedelta(days=days), dt.time(8)).timestamp()
    m.log("patient", **PATIENT)
    for i in range(days):
        day = dt.datetime.combine(end - dt.timedelta(days=days - 1 - i), dt.time())
        trend = 1 + 0.6 * i / days
        hours = rnd.choices(range(7, 23), weights=[2, 3, 3, 2, 2, 2, 2, 3, 4, 6, 7, 7, 6, 4, 2, 1], k=int(rnd.gauss(14, 3) * trend))
        for h in sorted(hours):
            clock[0] = day.replace(hour=h, minute=rnd.randrange(60)).timestamp()
            if rnd.random() < 0.22 * trend:
                m.log("repeat_question", hour=h)
            else:
                m.log("question", hour=h, repeat=False)
            if rnd.random() < 0.25:
                obj = rnd.choices(["spectacles", "keys", "pill box", "walking stick", "phone"], [5, 2, 3, 1, 2])[0]
                m.log("object_question", object=obj, known=rnd.random() < 0.8)
        for _ in range(rnd.choice([0, 0, 1, 1, 2])):
            clock[0] = day.replace(hour=rnd.randrange(10, 21)).timestamp()
            fam = rnd.random() < 0.3 * trend
            m.log("who_is_this", names=["Riya"] if fam else [None], family=["Riya"] if fam else [])
        for _ in range(rnd.randrange(6, 14)):
            clock[0] = day.replace(hour=rnd.randrange(7, 23)).timestamp()
            m.log("wake", word=rnd.choice(["mon", "maa", "dida"]), addressed=rnd.random() < 0.55)
        if i % 9 == 4:
            m.log("reminder_proposed", text="Evening walk with Meena at 5 pm")
    return m


if __name__ == "__main__":
    end = dt.date.fromisoformat(sys.argv[sys.argv.index("--end") + 1]) if "--end" in sys.argv else None
    days = int(sys.argv[sys.argv.index("--days") + 1]) if "--days" in sys.argv else 35
    m = run(sys.argv[1], days, end)
    print(m.q("SELECT kind, count(*) n FROM events GROUP BY kind").__len__(), "event kinds written")
