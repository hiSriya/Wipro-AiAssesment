.PHONY: test demo live phase1 phase1-ava phase2 phase2-compare phase3 phase3-real phase3-compare phase4 vad-compare

test:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 $(TARGET)

demo:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 demo

live:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 live

phase1:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase1

phase1-ava:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 ava

phase2:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase2

phase2-compare:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase2-compare

phase3:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase3

phase3-real:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase3-real

phase4:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 phase4

vad-compare:
	powershell -NoProfile -ExecutionPolicy Bypass -File make/test.ps1 vad-compare
