
import numpy as np

class SimplexSolver:
    def __init__(self, c, A, b, constraint_types):
        self.c = c
        self.A = A
        self.b = b
        self.constraint_types = constraint_types
        self.steps = []
        self.m, self.n = A.shape
        
        self.num_slack = 0
        self.num_artificial = 0

        # Normalize RHS
        for i in range(self.m):
            if self.b[i] < 0:
                self.b[i] *= -1
                self.A[i] *= -1
                if self.constraint_types[i] == "<=":
                    self.constraint_types[i] = ">="
                elif self.constraint_types[i] == ">=":
                    self.constraint_types[i] = "<="

        # Count variables
        for t in self.constraint_types:
            if t == "<=":
                self.num_slack += 1
            elif t == ">=":
                self.num_slack += 1
                self.num_artificial += 1
            elif t == "=":
                self.num_artificial += 1

        total_cols = self.n + self.num_slack + self.num_artificial + 1
        self.tableau = np.zeros((self.m + 1, total_cols))

        slack_idx = self.n
        artificial_idx = self.n + self.num_slack

        self.artificial_cols = []
        self.slack_cols = []

        self.var_names = []

        for i in range(self.n):
            self.var_names.append(f"x{i+1}")
        for i in range(self.num_slack):
            self.var_names.append(f"s{i+1}")
        for i in range(self.num_artificial):
            self.var_names.append(f"a{i+1}")

        self.var_names.append("RHS")

        # Build tableau
        self.constraint_indices = [] # Add this to track sensitivity columns
        self.initial_basis_cols = [] 

        for i in range(self.m):
            self.tableau[i, :self.n] = self.A[i]

            if self.constraint_types[i] == "<=":
                self.tableau[i, slack_idx] = 1
                self.initial_basis_cols.append(slack_idx) # Track it
                slack_idx += 1

            elif self.constraint_types[i] == ">=":
                self.tableau[i, slack_idx] = -1
                slack_idx += 1

                self.tableau[i, artificial_idx] = 1
                self.initial_basis_cols.append(artificial_idx) # Track it
                self.artificial_cols.append(artificial_idx)
                artificial_idx += 1

            elif self.constraint_types[i] == "=":
                self.tableau[i, artificial_idx] = 1
                self.initial_basis_cols.append(artificial_idx) # Track it
                self.artificial_cols.append(artificial_idx)
                artificial_idx += 1
            self.tableau[i, -1] = self.b[i]

        # Phase 1 objective
        for col in self.artificial_cols:
            self.tableau[-1, col] = 1

        for i in range(self.m):
            if self.constraint_types[i] in [">=", "="]:
                self.tableau[-1] -= self.tableau[i]

        self._record_step(phase="Phase 1 - Initial")

    def _record_step(self, pivot_row=None, pivot_col=None, phase=""):
        entering = None
        leaving = None
        
        # Calculate basic variables for the CURRENT tableau
        current_basis = self._get_basis()

        if pivot_col is not None:
            entering = self.var_names[pivot_col]

        if pivot_row is not None:
            # Map the leaving row to the actual variable name
            leaving = current_basis[pivot_row] if current_basis[pivot_row] else f"Row {pivot_row+1}"

        self.steps.append({
            "tableau": self.tableau.copy(),
            "pivot_row": pivot_row,
            "pivot_col": pivot_col,
            "phase": phase,
            "entering": entering,
            "leaving": leaving,
            "basis": current_basis  # 🔥 Send the basis to the frontend
        })

    def _simplex(self):
        while True:
            # Create a copy so we don't overwrite the actual tableau values
            z_row = self.tableau[-1, :-1].copy()
            
            # MASKING: Prevent artificial variables from re-entering in Phase 2
            if hasattr(self, 'current_phase') and self.current_phase == "Phase 2":
                for col in self.artificial_cols:
                    z_row[col] = 1e9  # Make it highly unattractive

            neg_indices = np.where(z_row < -1e-8)[0]

            if len(neg_indices) == 0:
                self._record_step(phase=f"{self.current_phase} - Optimal")
                break

            # Bland's rule
            pivot_col = neg_indices[0]

            col = self.tableau[:-1, pivot_col]
            rhs = self.tableau[:-1, -1]

            if np.all(col <= 1e-8):
                return "Unbounded"

            with np.errstate(divide='ignore'):
                ratios = np.where(col > 1e-8, rhs / col, np.inf)

            min_ratio = np.min(ratios)
            candidates = np.where(np.abs(ratios - min_ratio) < 1e-8)[0]
            pivot_row = candidates[0]
            self._record_step(pivot_row=pivot_row, pivot_col=pivot_col, phase=self.current_phase)
            self._pivot(pivot_row, pivot_col)

        return "Optimal"

    def solve(self):
        self.current_phase = "Phase 1"
        status = self._simplex()

        if status == "Unbounded":
            return "Unbounded", None, self.steps

        if abs(self.tableau[-1, -1]) > 1e-5:
            return "Infeasible", None, self.steps

        # self._remove_artificial()
        self._restore_basis()

        self.current_phase = "Phase 2"
        self._record_step(phase="Phase 2 - Start")

        self._set_original_objective()

        status = self._simplex()
        if status == "Unbounded":
            return "Unbounded", None, self.steps

        results = self._extract_results()
        return "Optimal", results, self.steps

    def _pivot(self, row, col):
        self.tableau[row] /= self.tableau[row, col]
        for r in range(self.tableau.shape[0]):
            if r != row:
                self.tableau[r] -= self.tableau[r, col] * self.tableau[row]

        # self._record_step(pivot_row=row, pivot_col=col, phase=self.current_phase)
    def _get_basis(self):
        """Identifies the basic variable for each row."""
        m = self.m
        n_total = self.tableau.shape[1] - 1
        basis = [""] * (m + 1)  # m constraints + 1 objective row
        TOL = 1e-8
        
        for j in range(n_total):
            col = self.tableau[:-1, j]
            # Check if column is a basic unit vector (one 1.0, rest 0.0)
            if np.sum(np.abs(col - 1) < TOL) == 1 and np.sum(np.abs(col) < TOL) == m - 1:
                row_idx = np.where(np.abs(col - 1) < TOL)[0][0]
                if basis[row_idx] == "": 
                    basis[row_idx] = self.var_names[j]
                    
        basis[-1] = "Z"  # The objective row
        return basis
    def _remove_artificial(self):
        # Save the Z-row values of the columns used for shadow prices
        # before they are potentially deleted.
        self.shadow_price_values = [self.tableau[-1, idx] for idx in self.constraint_indices]
        
        # Now safely remove artificial columns for Phase 2 calculation
        self.tableau = np.delete(self.tableau, self.artificial_cols, axis=1)

        self.var_names = [
            name for i, name in enumerate(self.var_names)
            if i not in self.artificial_cols
        ]
        
        # Update the mapping: If a saved index was after a deleted column, shift it left
        new_indices = []
        for idx in self.constraint_indices:
            shift = sum(1 for art_idx in self.artificial_cols if art_idx < idx)
            new_indices.append(idx - shift)
        self.constraint_indices = new_indices

        self.artificial_cols = []

    def _set_original_objective(self):
        TOL = 1e-8

        # 1. Reset the objective row
        self.tableau[-1, :] = 0
        self.tableau[-1, :self.n] = -self.c

        m = self.m
        n_total = self.tableau.shape[1] - 1 

        # 2. Iterate through all columns to find the basic ones
        for j in range(n_total):
            col = self.tableau[:-1, j]
            
            # Check if column j is a basic vector (one 1, rest 0s)
            if np.sum(np.abs(col - 1) < TOL) == 1 and np.sum(np.abs(col) < TOL) == m - 1:
                row_idx = np.where(np.abs(col - 1) < TOL)[0][0]
                
                # 3. Perform a row operation to zero out the Z-row entry
                factor = self.tableau[-1, j]
                if abs(factor) > TOL:
                    self.tableau[-1] -= factor * self.tableau[row_idx]
    def _restore_basis(self):
        TOL = 1e-8

        for i in range(self.m):
            for j in range(self.tableau.shape[1] - 1):
                col = self.tableau[:, j]

                if (
                    np.sum(np.abs(col[:-1] - 1) < TOL) == 1 and
                    np.sum(np.abs(col[:-1]) < TOL) == self.m - 1
                ):
                    row_idx = np.where(np.abs(col[:-1] - 1) < TOL)[0][0]

                    if row_idx == i:
                        if abs(self.tableau[i, j] - 1) > TOL:
                            self.tableau[i] /= self.tableau[i, j]

                        for r in range(self.m + 1):
                            if r != i:
                                self.tableau[r] -= self.tableau[r, j] * self.tableau[i]

                        break

   
    def _extract_results(self):
        import numpy as np
        TOL = 1e-8

        m = self.m
        n_total = self.tableau.shape[1] - 1  # excluding RHS

        # -----------------------------
        # 1. Identify basis variables
        # -----------------------------
        basis_vars = [-1] * m
        for j in range(n_total):
            col = self.tableau[:-1, j]
            if np.sum(np.abs(col - 1) < TOL) == 1 and np.sum(np.abs(col) < TOL) == m - 1:
                row_idx = np.where(np.abs(col - 1) < TOL)[0][0]
                basis_vars[row_idx] = j

        # -----------------------------
        # 2. Construct B and B^{-1}
        # -----------------------------
        A_full = self.tableau[:-1, :n_total]  # current matrix (after simplex)

        T = self.tableau
        A_bar = T[:-1, :-1]   # B⁻¹A
        xB = T[:-1, -1]       # B⁻¹b
        z_row = T[-1, :-1]    # Zj - Cj (note sign)
        # -----------------------------
        # 3. Basic solution x_B
        # -----------------------------
       
        # -----------------------------
        # 4. Variable values
        # -----------------------------
        var_values = np.zeros(self.n)
        for i in range(m):
            if basis_vars[i] < self.n:
                var_values[basis_vars[i]] = xB[i]

        # -----------------------------
        # 5. Dual variables (Shadow Prices)
        # -----------------------------
        
        shadow_prices = []
        for col_idx in self.initial_basis_cols:
            # Shadow prices are the values in the optimal Z-row under the initial basis
            shadow_prices.append(z_row[col_idx])
        # -----------------------------
        # 6. Reduced costs
        # -----------------------------
        reduced_costs = []
        for j in range(self.n):
            reduced_costs.append(-z_row[j])
        # -----------------------------
        # 7. Objective coefficient ranges
        # -----------------------------
        objective_ranges = []

        for j in range(self.n):

            if j in basis_vars:
                # BASIC VARIABLE
                i = basis_vars.index(j)

                lower = -float("inf")
                upper = float("inf")

                for k in range(n_total):
                    if k in basis_vars:
                        continue
                        
                    # 🔴 FIX: Skip artificial variables - they cannot enter the basis
                    if k in self.artificial_cols:
                        continue

                    coeff = A_bar[i, k]   # = B⁻¹A_k entry
                    rc_k = -z_row[k]      # Ck - Zk

                    if abs(coeff) > 1e-8:
                        val = rc_k / coeff

                        if coeff > 0:
                            lower = max(lower, val)  
                        else:
                            upper = min(upper, val)  

                objective_ranges.append({
                    "allowable_decrease": float(-lower if lower != -float("inf") else 1e9),
                    "allowable_increase": float(upper if upper != float("inf") else 1e9)
                })
            else:
                # NON-BASIC VARIABLE (FIXED)
                # Remove the negative sign; z_row is already positive at optimality
                rc = z_row[j] 

                objective_ranges.append({
                    # 🔴 FIX: Replaced float("inf") with 1e9 to be JSON compliant
                    "allowable_decrease": 1e9, 
                    "allowable_increase": float(rc)
                })
        # -----------------------------
        # 8. RHS Sensitivity
        # -----------------------------
        rhs_ranges = []

        for i in range(m):
            lower = -float("inf")
            upper = float("inf")
            
            # Get the exact column for this constraint's original basic variable
            b_inv_col_idx = self.initial_basis_cols[i]

            for row in range(m):
                coeff = A_bar[row, b_inv_col_idx]  # Correct column of B⁻¹
                const = xB[row]

                if abs(coeff) > 1e-8:
                    val = -const / coeff

                    if coeff > 0:
                        lower = max(lower, val)
                    else:
                        upper = min(upper, val)

            rhs_ranges.append({
                "allowable_decrease": float(-lower if lower != -float("inf") else 1e9),
                "allowable_increase": float(upper if upper != float("inf") else 1e9)
            })
        return {
            "vars": var_values.tolist(),
            "max_z": float(self.tableau[-1, -1]),
            "tableau": self.tableau.tolist(),
            "shadow_prices": shadow_prices,
            "reduced_costs": reduced_costs,
            "rhs_ranges": rhs_ranges,
            "objective_ranges": objective_ranges
        }