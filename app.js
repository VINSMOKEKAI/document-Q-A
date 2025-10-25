import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { PDFLoader } from 'langchain/document_loaders/fs/pdf';
import { TextLoader } from 'langchain/document_loaders/fs/text';
import { CheerioWebBaseLoader } from 'langchain/document_loaders/web/cheerio';
import { RecursiveCharacterTextSplitter } from 'langchain/text_splitter';
import { OllamaEmbeddings } from '@langchain/community/embeddings/ollama';
import { ChatGroq } from '@langchain/groq';
import { FaissStore } from '@langchain/community/vectorstores/faiss';
import { PromptTemplate } from '@langchain/core/prompts';
import { RunnableSequence, RunnablePassthrough } from '@langchain/core/runnables';
import { StringOutputParser } from '@langchain/core/output_parsers';

// -------------------------
// Setup
// -------------------------
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

dotenv.config();

// -------------------------
// Configuration
// -------------------------
const GROQ_API_KEY = process.env.GROQ_API_KEY;
if (!GROQ_API_KEY) {
  console.error('GROQ_API_KEY is missing in the .env file');
  process.exit(1);
}

const DOCS_DIR = path.join(__dirname, 'docs');
const CHUNK_SIZE = 1000;
const CHUNK_OVERLAP = 200;
const EMBEDDING_MODEL = 'nomic-embed-text:v1.5';
const LLM_MODEL = 'llama-3.1-8b-instant';

// -------------------------
// Prompt Template
// -------------------------
const promptTemplate = PromptTemplate.fromTemplate(
  `You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question.
In a markdown format with details.
If you don't know the answer, say that you don't know. Maximum three sentences.

Context: {context}

Question: {question}

Answer: `
);

// -------------------------
// Document Loader
// -------------------------
async function loadDocumentsFromDir(directory) {
  const documents = [];
  
  if (!fs.existsSync(directory)) {
    console.warn(`Directory ${directory} does not exist`);
    return documents;
  }

  const files = fs.readdirSync(directory);
  
  if (files.length === 0) {
    console.warn(`No files found in ${directory}`);
    return documents;
  }

  for (const file of files) {
    const filePath = path.join(directory, file);
    const ext = path.extname(file).toLowerCase();

    try {
      let loader;
      
      if (ext === '.pdf') {
        loader = new PDFLoader(filePath);
      } else if (ext === '.html' || ext === '.htm') {
        // For HTML files, read content and use Cheerio loader
        const htmlContent = fs.readFileSync(filePath, 'utf-8');
        loader = new CheerioWebBaseLoader(filePath);
      } else if (ext === '.txt') {
        loader = new TextLoader(filePath);
      } else {
        console.log(`Skipping unsupported file: ${file}`);
        continue;
      }

      const docs = await loader.load();
      documents.push(...docs);
      console.log(`Loaded ${file}`);
    } catch (error) {
      console.error(`Failed to load ${file}:`, error.message);
    }
  }

  return documents;
}

// -------------------------
// Helper Functions
// -------------------------
async function splitDocuments(documents) {
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
  });
  return await splitter.splitDocuments(documents);
}

function initializeEmbeddings() {
  return new OllamaEmbeddings({
    model: EMBEDDING_MODEL,
  });
}

async function initializeVectorStore(documents, embeddings) {
  return await FaissStore.fromDocuments(documents, embeddings);
}

function initializeLLM(apiKey) {
  return new ChatGroq({
    modelName: LLM_MODEL,
    apiKey: apiKey,
  });
}

function formatDocuments(docs) {
  return docs.map(doc => doc.pageContent).join('\n\n');
}

// -------------------------
// Main Application
// -------------------------
class DocumentQASystem {
  constructor() {
    this.qaChain = null;
    this.retriever = null;
  }

  async initialize() {
    try {
      console.log('Loading documents...');
      const documents = await loadDocumentsFromDir(DOCS_DIR);
      
      if (documents.length === 0) {
        console.error(`No documents found in ${DOCS_DIR}. Please add files to proceed.`);
        return false;
      }

      console.log(`Loaded ${documents.length} documents`);

      const chunks = await splitDocuments(documents);
      console.log(`Split into ${chunks.length} chunks`);

      console.log('Initializing embeddings...');
      const embeddings = initializeEmbeddings();

      console.log('Creating vector store...');
      const vectorStore = await initializeVectorStore(chunks, embeddings);

      this.retriever = vectorStore.asRetriever({ k: 4 });

      console.log('Initializing LLM...');
      const llm = initializeLLM(GROQ_API_KEY);

      // Create QA chain
      this.qaChain = RunnableSequence.from([
        {
          context: (input) => this.retriever.invoke(input).then(formatDocuments),
          question: new RunnablePassthrough(),
        },
        promptTemplate,
        llm,
        new StringOutputParser(),
      ]);

      console.log('Document Q&A system is ready!');
      return true;
    } catch (error) {
      console.error('Initialization failed:', error);
      return false;
    }
  }

  async query(question) {
    if (!this.qaChain || !this.retriever) {
      throw new Error('QA system not initialized');
    }

    try {
      const answer = await this.qaChain.invoke(question);
      const sourceDocs = await this.retriever.invoke(question);

      let sourcesText = '\n\n**Sources:**\n';
      sourceDocs.forEach((doc, i) => {
        const source = doc.metadata?.source || 'Unknown';
        const page = doc.metadata?.page || 'N/A';
        sourcesText += `${i + 1}. ${path.basename(source)} (Page: ${page})\n`;
      });

      return answer + sourcesText;
    } catch (error) {
      console.error('Error processing query:', error);
      throw error;
    }
  }
}

// -------------------------
// CLI Interface
// -------------------------
async function main() {
  // Create docs directory if it doesn't exist
  if (!fs.existsSync(DOCS_DIR)) {
    fs.mkdirSync(DOCS_DIR, { recursive: true });
    console.log(`Created ${DOCS_DIR} directory`);
  }

  const qaSystem = new DocumentQASystem();
  const initialized = await qaSystem.initialize();

  if (!initialized) {
    process.exit(1);
  }

  // Interactive CLI
  const readline = await import('readline');
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  console.log('\nAsk your questions (type "exit" to quit):\n');

  const askQuestion = () => {
    rl.question('Question: ', async (input) => {
      const question = input.trim();

      if (question.toLowerCase() === 'exit') {
        console.log('Goodbye!');
        rl.close();
        return;
      }

      if (!question) {
        askQuestion();
        return;
      }

      try {
        const answer = await qaSystem.query(question);
        console.log(`\nAnswer:\n${answer}\n`);
      } catch (error) {
        console.error('Error:', error.message);
      }

      askQuestion();
    });
  };

  askQuestion();
}

// Run the application
if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch(console.error);
}

export { DocumentQASystem };