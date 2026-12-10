.PHONY: test phase1 phase1-ava phase2 phase2-compare vad-compare

test:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 $(TARGET)

phase1:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase1

phase1-ava:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 ava

phase2:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase2

phase2-compare:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase2-compare

vad-compare:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 vad-compare
