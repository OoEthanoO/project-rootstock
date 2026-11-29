// Asks Apple's on-device Foundation Model one question and prints the answer.
// The prompt is read from standard input; nothing leaves the Mac.
//     echo "question" | ./afm
import Foundation
import FoundationModels

@main
struct AFM {
    static func main() async {
        let prompt = String(data: FileHandle.standardInput.readDataToEndOfFile(), encoding: .utf8) ?? ""
        let model = SystemLanguageModel.default
        guard case .available = model.availability else {
            FileHandle.standardError.write("unavailable: \(model.availability)\n".data(using: .utf8)!)
            exit(2)
        }
        do {
            let session = LanguageModelSession()
            let response = try await session.respond(to: prompt)
            print(response.content)
        } catch {
            FileHandle.standardError.write("error: \(error)\n".data(using: .utf8)!)
            exit(1)
        }
    }
}
