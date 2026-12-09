from pathlib import Path
from cef.research_progress import data_observations
from watchCEF import LogView


def test_relative_data_observations_do_not_mislabel_training_score_as_gap():
    cases=[dict(id='a',seed=2025,training_group='supplement',
                training_baseline={'objective':10})]
    records=[dict(instance_id='a',execution_id='run',valid=True,fitness=-5.,objective=9.5)]
    view=data_observations(cases,records)
    row=view['cases'][0]
    assert row['measured_training_score_pct']==[-5.]
    assert 'measured_gap_pct' not in row


def test_relative_round_log_names_training_score():
    record=dict(kind='round_complete',data=dict(round=1,
        metric='mean_relative_length_to_fixed_baseline_pct',winner=dict(fitness=-1.25)))
    text='\n'.join(LogView(Path('.')).consume(Path('search/facts.jsonl'),record))
    assert '相对基线' in text
    assert '训练gap' not in text


def test_export_counts_shared_experimental_solve_once(tmp_path):
    from test_cef_measured_loop import fixture
    engine, _, _, _ = fixture(tmp_path)
    engine.shared_measurements.archive.add('observation',dict(key='one',record=dict(elapsed=2.)))
    engine.archive.add('experimental_execution',dict(experiment_id='a',id='one',elapsed=2.,
                       observation_id='one',reused_observation=False))
    engine.archive.add('experimental_execution',dict(experiment_id='b',id='one',elapsed=2.,
                       observation_id='one',reused_observation=True))
    result=engine.export('paused','test')
    assert result['resource_usage']['solve_seconds']==2.
    assert result['resource_usage']['known_experimental_solve_seconds']==2.
