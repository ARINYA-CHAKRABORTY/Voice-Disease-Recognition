import com.unscripted.voicevital.audio.WavReader;
import com.unscripted.voicevital.ml.QualityGate;
import java.io.*;
import java.nio.*;

public class ReadFixture {
    public static void main(String[] args) throws Exception {
        float[] audio = WavReader.INSTANCE.readMono16k(new File(args[0]),16000,30.0);
        // AudioImporter writes a 16-bit WAV before the offline scoring step.
        for(int i=0; i<audio.length; i++)
            audio[i] = Math.max(-32768,Math.min(32767,Math.round(audio[i]*32768f))) / 32768f;
        if(!QualityGate.INSTANCE.check(audio,16000,args[1]).getPassed()) return;
        ByteBuffer buf=ByteBuffer.allocate(4*audio.length).order(ByteOrder.LITTLE_ENDIAN);
        buf.asFloatBuffer().put(audio);
        System.out.write(buf.array());
        System.out.flush();
    }
}
