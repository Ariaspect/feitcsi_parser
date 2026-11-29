SP = "/tmp/claude-1000/-home-cyphy-feitcsi-parser-wt-ml/fa963124-939d-4e6f-93f8-1515da3c59dc/scratchpad"
DECK = "/home/cyphy/.claude/projects/-home-cyphy-feitcsi-parser-wt-ml/6f17e5fa-6cdc-40d3-a6b5-96367c0714c5/tool-results/bvxwkvyqq.txt"
src = open(f"{SP}/newcal/review_deck.py").read()
src = src.replace('open("deck_final.txt")', f'open("{DECK}")').replace('pd.read_csv("newcal/deck_newcal_pool_rows.csv")', f'pd.read_csv("{SP}/newcal/deck_newcal_pool_rows.csv")')
exec(compile(src, "review_deck.py", "exec"))
