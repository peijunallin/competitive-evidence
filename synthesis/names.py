"""Supply names for fictional competitor passages."""
from __future__ import annotations
import random
from functools import lru_cache

FIRST = """James Mary John Patricia Robert Jennifer Michael Linda William Elizabeth David Barbara
Richard Susan Joseph Jessica Thomas Sarah Charles Karen Christopher Nancy Daniel Lisa Matthew Betty
Anthony Margaret Mark Sandra Donald Ashley Steven Kimberly Paul Emily Andrew Donna Joshua Michelle
Kenneth Carol Kevin Amanda Brian Dorothy George Melissa Timothy Deborah Ronald Stephanie Edward
Rebecca Jason Sharon Jeffrey Laura Ryan Cynthia Jacob Kathleen Gary Amy Nicholas Angela Eric Shirley
Jonathan Anna Stephen Brenda Larry Pamela Justin Emma Scott Nicole Brandon Helen Benjamin Samantha
Samuel Katherine Gregory Christine Frank Debra Alexander Rachel Raymond Carolyn Patrick Janet Jack
Catherine Dennis Maria Jerry Heather Tyler Diane Aaron Ruth Jose Julie Adam Olivia Nathan Joyce Henry
Virginia Douglas Victoria Zachary Kelly Peter Lauren Kyle Christina Walter Joan Ethan Evelyn Jeremy
Judith Harold Megan Keith Andrea Christian Cheryl Roger Hannah Noah Jacqueline Gerald Martha Carl
Gloria Terry Teresa Sean Ann Austin Sara Arthur Madison Lawrence Frances Jesse Kathryn Dylan Janice
Bryan Jean Joe Abigail Jordan Alice Billy Julia Bruce Judy Albert Sophia Willie Grace Gabriel Denise
Logan Amber Alan Doris Juan Marilyn Wayne Danielle Roy Beverly Ralph Isabella Randy Theresa Eugene
Diana Vincent Natalie Russell Brittany Elijah Charlotte Louis Marie Bobby Kayla Philip Alexis Johnny
Lori""".split()

LAST = """Smith Johnson Williams Brown Jones Garcia Miller Davis Rodriguez Martinez Hernandez Lopez
Gonzalez Wilson Anderson Thomas Taylor Moore Jackson Martin Lee Perez Thompson White Harris Sanchez
Clark Ramirez Lewis Robinson Walker Young Allen King Wright Scott Torres Nguyen Hill Flores Green
Adams Nelson Baker Hall Rivera Campbell Mitchell Carter Roberts Gomez Phillips Evans Turner Diaz
Parker Cruz Edwards Collins Reyes Stewart Morris Morales Murphy Cook Rogers Gutierrez Ortiz Morgan
Cooper Peterson Bailey Reed Kelly Howard Ramos Kim Cox Ward Richardson Watson Brooks Chavez Wood
James Bennett Gray Mendoza Ruiz Hughes Price Alvarez Castillo Sanders Patel Myers Long Ross Foster
Jimenez Powell Jenkins Perry Russell Sullivan Bell Coleman Butler Henderson Barnes Gonzales Fisher
Vasquez Simmons Romero Jordan Patterson Alexander Hamilton Graham Reynolds Griffin Wallace Moreno
West Cole Hayes Bryant Herrera Gibson Ellis Tran Medina Aguilar Stevens Murray Ford Castro Marshall
Owens Harrison Fernandez Mcdonald Woods Washington Kennedy Wells Vargas Henry Chen Freeman Webb
Tucker Guzman Burns Crawford Olson Simpson Porter Hunter Gordon Mendez Silva Shaw Snyder Mason
Dixon Munoz Hunt Hicks Holmes Palmer Wagner Black Robertson Boyd Rose Stone Salazar Fox Warren
Mills Meyer Rice Schmidt Garza Daniels Ferguson Nichols Stephens Soto Weaver Ryan Gardner Payne
Grant Dunn Kelley Spencer Hawkins Arnold Pierce Vazquez Hansen Peters Santos Hart Bradley Knight
Elliott Cunningham Duncan Armstrong Hudson Carroll Lane Riley Andrews Alvarado Ray Delgado Berry
Perkins Hoffman Johnston Matthews Pena Richards Contreras Willis Carpenter Lawrence Sandoval
Guerrero George Chapman Rios Estrada Ortega Watkins Greene Nunez Wheeler Valdez Harper Burke
Larson Santiago Maldonado Morrison Franklin Carlson Austin Dominguez Carr Lawson Jacobs Obrien
Lynch Singh Vega Bishop Montgomery Oliver Jensen Harvey Williamson Gilbert Dean Sims Espinoza
Howell Li Wong Reid Hanson Le Mccoy Garrett Burton Fuller Wang Weber Welch Rojas Lucas Marquez
Fields Park Yang Little Banks Padilla Day Walsh Bowman Schultz Luna Fowler Mejia""".split()

POOL_SIZE = 1000
POOL_SEED = 20260906


@lru_cache(maxsize=1)
def build_pool(n: int = POOL_SIZE, seed: int = POOL_SEED) -> list[str]:
    """Build a deterministic list of names from the supplied seed."""
    rng = random.Random(seed)
    seen, out = set(), []
    while len(out) < n:
        nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if nm in seen:
            continue
        seen.add(nm); out.append(nm)
    return out


VOWELS = "aeiou"
CONSONANTS = "bcdfghjklmnprstvwy"


def perturb_name(name: str, rng: random.Random, forbid: set[str] | None = None) -> str:
    """Change one noninitial letter and preserve the name's readability."""
    idx = [i for i, ch in enumerate(name)
           if ch.isalpha() and i > 0 and name[i - 1].isalpha()]
    if not idx:
        return name
    rng.shuffle(idx)
    for i in idx:
        low = name[i].lower()
        bank = VOWELS if low in VOWELS else CONSONANTS
        cands = [c for c in bank if c != low]
        rng.shuffle(cands)
        for ch in cands:
            out = name[:i] + (ch.upper() if name[i].isupper() else ch) + name[i + 1:]
            if out != name and (not forbid or out not in forbid):
                return out
    return name


def sample_names(rng: random.Random, k: int = 3) -> list[str]:
    """Sample names and perturb them for the candidate passage."""
    pool = build_pool()
    forbid = set(pool)
    return [perturb_name(n, rng, forbid) for n in rng.sample(pool, k)]
