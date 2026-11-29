# ROS 2 Jazzy puts /opt/ros/jazzy python3.12 site-packages on PYTHONPATH, which
# leaks into this venv and breaks pytest plugin autoload. `env -u PYTHONPATH`
# keeps every target inside the venv only.
PY := env -u PYTHONPATH .venv/bin/python
UV := env -u PYTHONPATH uv

REPRO := env -u PYTHONPATH .venv-repro/bin/python

.PHONY: venv venv-repro test run compare-envs clean-pyc results figures figures-en paper-check refs-gate paper-en-generate paper-en-check paper-en paper-en-supplement paper-en-submit-check

venv:
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python .venv/bin/python -e .

test:
	$(PY) -m pytest

run:
	$(PY) -m src.run --config configs/E0_connectome_pilot.yaml --split dev --seed 0

# reproduction environment: the upstream pins (python 3.10, brian2 2.5.1,
# numpy 1.24, pandas 1.4.3, pyarrow 11, joblib 1.2, setuptools 67.8)
venv-repro:
	$(UV) venv --python 3.10 .venv-repro
	$(UV) pip install --python .venv-repro/bin/python "brian2==2.5.1" "numpy==1.24.*" \
	  "pandas==1.4.3" "pyarrow==11.0.0" "joblib==1.2.0" "setuptools==67.8.0" "cython==0.29.33"

compare-envs:
	$(PY) src/circuit/env_compare.py
	$(PY) src/circuit/env_compare.py --mode poisson
	$(PY) src/circuit/env_compare.py --dt-ms 0.05

clean-pyc:
	find . -name '__pycache__' -prune -exec rm -rf {} + -o -name '*.py[co]' -delete

# 논문용 결과 모으기 (reports/ -> results/<단계>/, 출처는 MANIFEST.csv)
results:
	$(PY) scripts/collect_results.py --apply

# 그림 전부 재생성 (입력은 results/ 만, 출력은 PDF+PNG)
figures:
	$(PY) figures/make_all.py

# 영문 원고용 그림 (D454): 같은 스크립트 · 같은 자료, 글자만 영어 (figures/i18n_en.py) -> figures/out_en/
figures-en:
	FIG_LANG=en $(PY) figures/make_all.py

# 논문 문장의 숫자가 results/의 값과 같은지 + 참고문헌 표가 규칙을 지키는지 검사
# (paper/numbers.csv · paper/06_references.md)
paper-check:
	$(PY) scripts/check_paper_numbers.py
	$(PY) scripts/check_references.py

# 영어 원고 빌드 관문 (D357 3번): 본문이 인용하는 줄에 [확인 필요]가 있으면 실패한다.
# 미인용 줄은 경고만 하고 BibTeX에서 빠진다.
refs-gate:
	$(PY) scripts/check_references.py --build-gate

# 영어 원고 (D358). 생성물은 손으로 고치지 않는다.
paper-en-generate:
	$(PY) scripts/make_number_macros.py
	$(PY) scripts/make_bibtex.py

paper-en-check: paper-en-generate
	$(PY) scripts/check_references.py --build-gate
	$(PY) scripts/check_paper_en.py

# 투고 전 검사까지 (자리표시·한글·미정의 매크로). 원고를 쓰는 동안은 실패가 정상이다.
paper-en-submit-check: paper-en-generate
	$(PY) scripts/check_paper_en.py --submit

# 보충자료 PDF (D371). 본문과 같은 숫자 매크로를 쓴다.
paper-en-supplement: paper-en-generate
	@cd paper_en && if command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode supplement.tex > /dev/null; \
		pdflatex -interaction=nonstopmode supplement.tex > /dev/null; \
		if grep -q "^!" supplement.log; then \
			echo "[paper_en] 보충자료 LaTeX 오류:"; grep -A3 "^!" supplement.log | head -30; exit 1; \
		fi; \
		if grep -qE "Warning: (Citation|Reference).*undefined" supplement.log; then \
			echo "[paper_en] 보충자료에 정의되지 않은 참조:"; \
			grep -E "Warning: (Reference|Citation).*undefined" supplement.log | head; exit 1; \
		fi; \
		echo "[paper_en] 보충자료 $$(grep -oE 'Output written on supplement.pdf \([0-9]+ pages' supplement.log | tail -1)"; \
	else \
		echo "[paper_en] LaTeX 엔진이 없다"; exit 1; \
	fi

paper-en: paper-en-check
	@cd paper_en && if command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode main.tex; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		rm -f main.bbl main.aux main.blg; \
		pdflatex -interaction=nonstopmode main.tex > /dev/null; \
		bibtex main > /dev/null; \
		pdflatex -interaction=nonstopmode main.tex > /dev/null; \
		pdflatex -interaction=nonstopmode main.tex > /dev/null; \
		if grep -q "^!" main.log; then \
			echo "[paper_en] LaTeX 오류가 있다:"; grep -a -A3 "^!" main.log | head -40; exit 1; \
		fi; \
		if grep -qE "Warning: (Citation|Reference).*undefined" main.log; then \
			echo "[paper_en] 정의되지 않은 인용·참조가 있다:"; \
			grep -aE "Warning: (Citation|Reference).*undefined" main.log | head -20; exit 1; \
		fi; \
		echo "[paper_en] $$(grep -oE 'Output written on main.pdf \([0-9]+ pages' main.log | tail -1)"; \
	else \
		echo "[paper_en] LaTeX 엔진이 없다 - PDF를 만들지 못한다."; \
		echo "[paper_en] 설치: sudo apt install texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra"; \
		echo "[paper_en] (또는 conda install -c conda-forge tectonic). 원고·생성물·검사는 엔진 없이도 돈다."; \
		exit 1; \
	fi
