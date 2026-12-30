package config

// ProviderInfo describes a provider the setup wizard can configure. It is what
// lets a new user pick a name from a list instead of having to know a base URL
// and the name of an environment variable.
type ProviderInfo struct {
	// ID is also the name of the profile the wizard saves.
	ID    string
	Label string
	Hint  string
	// Profile is the starting point: endpoint, key variable and, when Kiwi
	// suggests one, a model. An empty Model means "choose from the list".
	Profile Profile
	// KeyURL is where the user gets a key.
	KeyURL string
	// ListURL is the base for the model list when it is not Profile.BaseURL.
	ListURL string
	// KeyCheckURL answers 401 to a bad key. It is only for providers whose
	// model list is public, where listing models proves nothing about the key.
	KeyCheckURL string
	// Local marks a server on the user's own machine: no key, and an address
	// that may need changing.
	Local bool
	// Start tells the user how to get a local server going.
	Start string
	// Env are the variables a cloud needs instead of a single API key.
	Env []EnvPrompt
	// Note is said before asking for Env.
	Note string
}

// EnvPrompt is one environment variable the wizard asks for.
type EnvPrompt struct {
	Name     string
	Example  string
	Secret   bool
	Optional bool
}

// Providers is the wizard's catalogue, in the order it is shown.
func Providers() []ProviderInfo {
	defaults := Default().Profiles
	compatible := func(baseURL, keyEnv string) Profile {
		return Profile{Provider: KindOpenAI, BaseURL: baseURL, APIKeyEnv: keyEnv}
	}
	return []ProviderInfo{
		{ID: "sonnet", Label: "Anthropic", Hint: "Claude", Profile: defaults["sonnet"],
			KeyURL: "https://console.anthropic.com/settings/keys"},
		{ID: "gpt", Label: "OpenAI", Hint: "GPT", Profile: defaults["gpt"],
			KeyURL: "https://platform.openai.com/api-keys"},
		{ID: "openrouter", Label: "OpenRouter", Hint: "models from many providers with one key", Profile: defaults["openrouter"],
			KeyURL: "https://openrouter.ai/settings/keys", KeyCheckURL: "https://openrouter.ai/api/v1/key"},
		{ID: "local", Label: "Ollama", Hint: "on your machine, no key", Profile: defaults["local"],
			Local: true, Start: "Start it with `ollama serve` and download a model, for example `ollama pull qwen3-coder`."},
		{ID: "lmstudio", Label: "LM Studio", Hint: "on your machine, no key", Profile: compatible("http://localhost:1234/v1", ""),
			Local: true, Start: "Load a model in LM Studio and start its local server."},
		{ID: "gemini", Label: "Google Gemini", Profile: defaults["gemini"],
			KeyURL: "https://aistudio.google.com/apikey"},
		{ID: "groq", Label: "Groq", Profile: defaults["groq"],
			KeyURL: "https://console.groq.com/keys"},
		{ID: "deepseek", Label: "DeepSeek", Profile: defaults["deepseek"],
			KeyURL: "https://platform.deepseek.com/api_keys"},
		{ID: "mistral", Label: "Mistral", Profile: defaults["mistral"],
			KeyURL: "https://console.mistral.ai/api-keys"},
		{ID: "xai", Label: "xAI", Hint: "Grok", Profile: defaults["xai"],
			KeyURL: "https://console.x.ai"},
		{ID: "moonshot", Label: "Moonshot AI", Hint: "Kimi", Profile: defaults["moonshot"],
			KeyURL: "https://platform.moonshot.ai/console/api-keys"},
		{ID: "zai", Label: "Z.ai", Hint: "GLM", Profile: compatible("https://api.z.ai/api/paas/v4", "ZAI_API_KEY"),
			KeyURL: "https://z.ai/manage-apikey/apikey-list"},
		{ID: "zhipu", Label: "Zhipu", Hint: "GLM, mainland China", Profile: defaults["zhipu"],
			KeyURL: "https://open.bigmodel.cn/usercenter/apikeys"},
		{ID: "qwen", Label: "Alibaba Cloud", Hint: "Qwen, international", Profile: compatible("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
			KeyURL: "https://modelstudio.console.alibabacloud.com"},
		{ID: "minimax", Label: "MiniMax", Profile: compatible("https://api.minimax.io/v1", "MINIMAX_API_KEY"),
			KeyURL: "https://platform.minimax.io"},
		{ID: "cerebras", Label: "Cerebras", Profile: defaults["cerebras"],
			KeyURL: "https://cloud.cerebras.ai"},
		{ID: "together", Label: "Together AI", Profile: defaults["together"],
			KeyURL: "https://api.together.ai/settings/api-keys"},
		{ID: "fireworks", Label: "Fireworks AI", Profile: defaults["fireworks"],
			KeyURL: "https://app.fireworks.ai/settings/users/api-keys"},
		{ID: "deepinfra", Label: "DeepInfra", Profile: defaults["deepinfra"],
			KeyURL: "https://deepinfra.com/dash/api_keys"},
		{ID: "nvidia", Label: "NVIDIA NIM", Profile: compatible("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
			KeyURL: "https://build.nvidia.com/settings/api-keys"},
		{ID: "huggingface", Label: "Hugging Face", Hint: "Inference Providers", Profile: compatible("https://router.huggingface.co/v1", "HF_TOKEN"),
			KeyURL: "https://huggingface.co/settings/tokens"},
		{ID: "sambanova", Label: "SambaNova", Profile: compatible("https://api.sambanova.ai/v1", "SAMBANOVA_API_KEY"),
			KeyURL: "https://cloud.sambanova.ai/apis"},
		{ID: "vercel", Label: "Vercel AI Gateway", Hint: "models from many providers with one key", Profile: compatible("https://ai-gateway.vercel.sh/v1", "AI_GATEWAY_API_KEY"),
			KeyURL: "https://vercel.com/docs/ai-gateway"},
		{ID: "perplexity", Label: "Perplexity", Profile: defaults["perplexity"],
			KeyURL: "https://www.perplexity.ai/settings/api", ListURL: "https://api.perplexity.ai/v1"},
		{ID: "azure", Label: "Azure OpenAI", Hint: "your own deployment", Profile: Profile{Provider: KindAzureOpenAI},
			Env: []EnvPrompt{
				{Name: "AZURE_RESOURCE_NAME", Example: "my-resource"},
				{Name: "AZURE_API_KEY", Secret: true},
			}},
		{ID: "vertex", Label: "Google Vertex AI", Hint: "Claude, with your Google Cloud account", Profile: defaults["vertex"],
			Note: "Vertex uses your machine's Google credentials: run `gcloud auth application-default login` first.",
			Env: []EnvPrompt{
				{Name: "GOOGLE_VERTEX_PROJECT", Example: "my-project"},
				{Name: "GOOGLE_VERTEX_LOCATION", Example: "us-east5"},
			}},
		{ID: "bedrock", Label: "AWS Bedrock", Hint: "Claude, with your AWS account", Profile: defaults["bedrock"],
			Note: "Bedrock uses your machine's AWS credentials: a profile, AWS_* variables or the machine role.",
			Env: []EnvPrompt{
				{Name: "AWS_REGION", Example: "us-east-1, or empty to use your AWS profile's", Optional: true},
			}},
	}
}
