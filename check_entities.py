import synth_trade as st
bad_imp = bad_exp = 0; tot = 0
for seed in range(10):
    for rs, ov in ((1.0, 0.5), (1.0, 0.0), (1.0, 1.0), (0.0, 0.5)):
        df = st.generate_relational(relational_strength=rs, entity_overlap=ov, seed=seed)
        ci = df.groupby("importer").client_id.nunique(); ce = df.groupby("exporter").client_id.nunique()
        bad_imp += int((ci > 1).sum()); bad_exp += int((ce > 1).sum()); tot += len(ci) + len(ce)
        # rings: does any ring touch more than one client?
        multi = int((df[df.label == 1].groupby("ring").client_id.nunique() > 1).sum())
        assert multi == 0, "ring spans clients"
print(f"entities checked: {tot}; importers appearing in >1 client: {bad_imp}; exporters appearing in >1 client: {bad_exp}")
print("rings spanning more than one client: 0 (asserted over 40 generated graphs)")
