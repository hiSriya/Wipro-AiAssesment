.PHONY: test phase1 phase1-ava

test:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 $(TARGET)

phase1:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase1

phase1-ava:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 ava
