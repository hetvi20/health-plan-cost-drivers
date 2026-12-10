"""Synthetic employer health-plan data + PMPM driver analysis. No real PHI."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
N = 3000
months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")

members = pd.DataFrame({
    "member_id": np.arange(1, N+1),
    "age": rng.integers(1, 65, N),
    "gender": rng.choice(["F","M"], N),
    "plan": rng.choice(["PPO","HDHP","HMO"], N, p=[.5,.3,.2]),
    "relationship": rng.choice(["Employee","Spouse","Child"], N, p=[.55,.2,.25])})

start = rng.choice(24, N, p=[.77]+[.01]*23)
enroll = pd.DataFrame([(m, months[i]) for m, s in zip(members.member_id, start)
                       for i in range(s, 24)], columns=["member_id","month"])

# category: (claims per member-month, mean allowed-to-plan cost)
base = {"Inpatient":(.006,14000), "Outpatient":(.06,1100), "Professional":(.40,170),
        "Emergency":(.016,1500), "Generic Rx":(.55,25), "Specialty Rx":(.006,4200)}
# 2025 changes planted on purpose: (utilization multiplier, unit cost multiplier)
trend = {"Inpatient":(1.0,1.12), "Specialty Rx":(1.45,1.05), "Emergency":(1.08,1.04)}

frames = []
for year in (2024, 2025):
    mm = enroll[enroll.month.dt.year == year]
    for cat, (u, c) in base.items():
        tu, tc = trend.get(cat, (1.02,1.03)) if year == 2025 else (1,1)
        n = rng.poisson(u*tu*len(mm))
        f = mm.iloc[rng.integers(0, len(mm), n)].copy()
        f["category"] = cat
        f["paid_amount"] = (rng.gamma(2, c*tc/2, n)).round(2)
        frames.append(f)
claims = pd.concat(frames, ignore_index=True).rename(columns={"month":"incurred_month"})
claims["paid_date"] = claims.incurred_month + pd.to_timedelta(rng.gamma(2,25,len(claims)).astype(int), unit="D")
claims.insert(0, "claim_id", np.arange(1, len(claims)+1))
# Same 3-month runout for both years, so they compare fairly
cutoff = pd.to_datetime((claims.incurred_month.dt.year+1).astype(str) + "-03-31")
claims = claims[claims.paid_date <= cutoff]

members.to_csv("data/dim_member.csv", index=False)
enroll.to_csv("data/fact_enrollment.csv", index=False)
claims.to_csv("data/fact_claims.csv", index=False)

# Driver decomposition: PMPM = utilization x unit cost
yr = claims.incurred_month.dt.year
mm = enroll.groupby(enroll.month.dt.year).size()
g = claims.groupby([yr.rename("year"), "category"]).paid_amount.agg(["size","sum"])
a, b = g.loc[2024], g.loc[2025]
u0, u1 = a["size"]/mm[2024], b["size"]/mm[2025]
c0, c1 = a["sum"]/a["size"], b["sum"]/b["size"]
out = pd.DataFrame({"pmpm_2024":u0*c0, "pmpm_2025":u1*c1,
                    "from_utilization":(u1-u0)*c0, "from_unit_cost":(c1-c0)*u1})
out["change"] = out.pmpm_2025 - out.pmpm_2024
out = out.sort_values("change", ascending=False)
out.loc["TOTAL"] = out.sum()
out.round(2).to_csv("data/driver_summary.csv")
print(out.round(2).to_string()); print(mm)

tot = claims.groupby([yr, "member_id"]).paid_amount.sum()
for y in (2024, 2025):
    t = tot.loc[y]; big = t[t >= 50000]
    print(y, "claimants>=50k", len(big), "share", round(big.sum()/t.sum(),3))
