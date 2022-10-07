.PHONY: clean-runs clean-plots clean-stan clean-all analysis
.ONESHELL :

ACTIVATE_VENV = .venv/bin/activate
REQUIREMENTS_FILE = requirements.txt
ENV = env.txt

ifeq ($(OS),Windows_NT)
	INSTALL_CMDSTAN_FLAGS = --compiler
	ACTIVATE_VENV = .venv/Scripts/activate
else
	INSTALL_CMDSTAN_FLAGS =
endif

$(ACTIVATE_VENV):
	python -m venv .venv --prompt=clonal_variation

$(ENV): $(ACTIVATE_VENV) $(REQUIREMENTS_FILE)
	. $(ACTIVATE_VENV) && (\
	  python -m pip install --upgrade pip; \
	  python -m pip install -r $(REQUIREMENTS_FILE); \
	  install_cmdstan $(INSTALL_CMDSTAN_FLAGS); \
	  echo "environment updated" > $(ENV); \
	)

analysis: $(ENV)
	. $(ACTIVATE_VENV) && (\
	  python prepare_data.py; \
	  python sample.py; \
	  jupyter execute analyse.ipynb; \
	)

clean-stan:
	$(RM) $(shell find ./src/stan -perm +100 -type f) # remove binary files
	$(RM) ./src/stan/*.hpp

clean-runs:
	$(RM) -r results/runs/*/

clean-plots:
	$(RM) -r results/plots/*.png

clean-prepared-data:
	$(RM) -r data/prepared/*/

clean-all: clean-prepared-data clean-stan clean-runs clean-plots
