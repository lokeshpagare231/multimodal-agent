Add-Type -AssemblyName System.Speech
$out = Join-Path $PSScriptRoot "..\samples"
$lecture = "Welcome to today's short lecture on neural networks. A neural network is a computing system loosely inspired by the human brain. It is made of layers of connected units called neurons. Each connection has a weight that is adjusted during training. The network learns by comparing its predictions to the correct answers and reducing the error using a method called backpropagation. Deep networks stack many layers, which lets them learn complex patterns in images, text, and audio. Training requires large amounts of data and significant computing power. Once trained, the model can make fast predictions on new inputs. That is the core idea behind modern deep learning."
$topic = "In this update we review the product roadmap for version two. The biggest priority is reducing onboarding drop off for new users. Engineering finished the checkout caching work and latency is much better now. Design will deliver mockups for a minimal onboarding flow. We also discussed approving a new backend engineer to support the roadmap. Overall the team is aligned on planning for the next quarter."
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToWaveFile((Join-Path $out "lecture.wav")); $s.Speak($lecture)
$s.SetOutputToWaveFile((Join-Path $out "topic_audio.wav")); $s.Speak($topic)
$s.Dispose()
Write-Output "audio samples written to $out"
