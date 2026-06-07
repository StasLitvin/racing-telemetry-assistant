
def build_feature_store(csv_dir: Path, toe_test_xlsx: Path, out_parquet: Path):

    setups = pd.read_excel(toe_test_xlsx, sheet_name='Toe Test')
    setups = setups[['Run', 'Front_toe', 'Rear_toe', 'Type', 'AB_Block']]

    rows = []
    for csv_file in sorted(csv_dir.glob('*.csv')):
        run_num = extract_run_number(csv_file.name)
        setup_row = setups[setups['Run'] == run_num].iloc[0].to_dict()
        run_type = 'PUSH_ONLY' if run_num >= 21 else setup_row['Type']

        meta, df = parse_motec_csv(csv_file, setup_info=setup_row)
        laps = split_into_laps(df, meta.beacon_markers)

        for i, lap in enumerate(laps):
            kpi = compute_lap_kpi(lap, i)
            kpi.update({
                'run': run_num,
                'front_toe': setup_row['Front_toe'],
                'rear_toe':  setup_row['Rear_toe'],
                'type':      setup_row['Type'],
                'ab_block':  setup_row['AB_Block'],
                'is_push':   is_push_lap(i, run_type),
            })
            rows.append(kpi)

    feat = pd.DataFrame(rows)
    feat.to_parquet(out_parquet)
    return feat
