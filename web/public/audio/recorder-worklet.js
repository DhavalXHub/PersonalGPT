// Copies each block of microphone samples to the page, which turns them into a WAV file.
// The audio never leaves this computer: the page sends the WAV only to the local PersonalGPT server.
class PersonalGptRecorder extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
}
registerProcessor("pgpt-recorder", PersonalGptRecorder);
