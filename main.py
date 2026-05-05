from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from solver_engine import SimplexSolver

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/solve")
def solve_lpp(data: dict):
    c = np.array(data["c"], dtype=float)
    A = np.array(data["A"], dtype=float)
    b = np.array(data["b"], dtype=float)
    
    constraint_types = data["constraint_types"]

    print("Received data:", c, A, b, constraint_types)

    solver = SimplexSolver(c, A, b, constraint_types)
    status, results, steps = solver.solve()

    # =========================
    # ✅ CLEAN RESULTS (UPDATED)
    # =========================
    if results:
        results = {
            "vars": [float(x) for x in results["vars"]],
            "max_z": float(results["max_z"]),
            "tableau": [[float(x) for x in row] for row in results["tableau"]],
            "shadow_prices": [float(x) for x in results["shadow_prices"]],
            "col_names": solver.var_names,

            # 🔥 NEW: Sensitivity Data
            "reduced_costs": [
                float(x) for x in results.get("reduced_costs", [])
            ],

            "rhs_ranges": [
                {
                    "allowable_increase": float(r["allowable_increase"]),
                    "allowable_decrease": float(r["allowable_decrease"]),
                }
                for r in results.get("rhs_ranges", [])
            ],

            "objective_ranges": [
                {
                    "allowable_increase": float(r["allowable_increase"]),
                    "allowable_decrease": float(r["allowable_decrease"]),
                }
                for r in results.get("objective_ranges", [])
            ],
        }

    # =========================
    # ✅ CLEAN STEPS (UNCHANGED)
    # =========================
    clean_steps = []
    for step in steps:
        clean_steps.append({
            "tableau": [[float(x) for x in row] for row in step["tableau"]],
            "pivot_row": int(step["pivot_row"]) if step["pivot_row"] is not None else None,
            "pivot_col": int(step["pivot_col"]) if step["pivot_col"] is not None else None,
            "phase": str(step["phase"]),
            
            # 🔥 NEW: Forward the basis, entering, and leaving properties
            "entering": str(step["entering"]) if step.get("entering") is not None else None,
            "leaving": str(step["leaving"]) if step.get("leaving") is not None else None,
            "basis": [str(v) for v in step.get("basis", [])] if step.get("basis") else None,
        })
    # =========================
    # ✅ RESPONSE
    # =========================
    return {
        "status": str(status),
        "results": results,
        "steps": clean_steps,
        "input": {
                "A": A.tolist(),
                "b": b.tolist(),
                "c": c.tolist()
        }
    }