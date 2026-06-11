const ingestBtn = document.getElementById(
  "ingestBtn"
);

const sendBtn = document.getElementById(
  "sendBtn"
);

const urlInput = document.getElementById(
  "urlInput"
);

const questionInput = document.getElementById(
  "questionInput"
);

const chatBox = document.getElementById(
  "chatBox"
);

const ingestStatus = document.getElementById(
  "ingestStatus"
);
const websiteSelect = document.getElementById(
  "websiteSelect"
);


// -----------------------------------
// ADD MESSAGE TO CHAT
// -----------------------------------

function addMessage(
  text,
  role,
  sources = []
) {

  const emptyState = document.querySelector(
    ".empty-state"
  );

  if (emptyState) {

    emptyState.remove();
  }

  const messageDiv =
    document.createElement("div");

  messageDiv.classList.add(
    "message",
    role
  );

  messageDiv.innerHTML = `
    <p>${text}</p>
  `;

  // -----------------------------------
  // SOURCES
  // -----------------------------------

  if (
    sources &&
    sources.length > 0
  ) {

    const sourcesDiv =
      document.createElement("div");

    sourcesDiv.classList.add(
      "sources"
    );

    sourcesDiv.innerHTML =
      "<strong>Sources:</strong>";

    sources.forEach(source => {

      const link =
        document.createElement("a");

      link.href = source;

      link.target = "_blank";

      link.innerText = source;

      sourcesDiv.appendChild(link);
    });

    messageDiv.appendChild(
      sourcesDiv
    );
  }

  chatBox.appendChild(messageDiv);

  chatBox.scrollTop =
    chatBox.scrollHeight;
}

async function loadWebsites() {
  console.log("loadWebsites called");
  try {

    const response =
      await fetch(
        "http://127.0.0.1:8000/websites"
      );

    const websites =
      await response.json();

    websiteSelect.innerHTML = "";

    websites.forEach(site => {

      const option =
        document.createElement(
          "option"
        );

      option.value = site.id;

      option.textContent =
        site.name;

      websiteSelect.appendChild(
        option
      );
    });

  } catch (error) {

    console.error(
      "Failed to load websites",
      error
    );
  }
}
// -----------------------------------
// INGEST WEBSITE
// -----------------------------------

ingestBtn.addEventListener(
  "click",
  async () => {

    const url = urlInput.value;

    if (!url) return;

    try {

      ingestStatus.innerText =
        "Ingesting website...";

      const response =
        await fetch(
          "http://127.0.0.1:8000/ingest",
          {
            method: "POST",

            headers: {
              "Content-Type":
              "application/json"
            },

            body: JSON.stringify({
              url: url
            })
          }
        );

      const data =
        await response.json();

      ingestStatus.innerText =
        data.message;
      await loadWebsites();

    } catch (error) {

      ingestStatus.innerText =
        "Failed to ingest website.";
    }
  }
);


// -----------------------------------
// SEND QUESTION (STREAMING)
// -----------------------------------

async function sendQuestion() {
  const websiteId = websiteSelect.value;
  const question =
    questionInput.value.trim();

  if (!question) return;

  addMessage(
    question,
    "user"
  );

  questionInput.value = "";

  try {
    if (!websiteId) {

        alert("Please select a website");

        return;
    }
    const response =
      await fetch(
        "http://127.0.0.1:8000/stream",
        {
          method: "POST",

          headers: {
            "Content-Type":
            "application/json"
          },

          body: JSON.stringify({
            website_id: parseInt(websiteId),
            question: question
          })
        }
      );

    // Remove empty state if present

    const emptyState =
      document.querySelector(
        ".empty-state"
      );

    if (emptyState) {
      emptyState.remove();
    }

    // Create empty AI message

    const messageDiv =
      document.createElement("div");

    messageDiv.classList.add(
      "message",
      "ai"
    );

    const paragraph =
      document.createElement("p");

    messageDiv.appendChild(
      paragraph
    );

    chatBox.appendChild(
      messageDiv
    );

    // Read stream

    const reader =
      response.body.getReader();

    const decoder =
      new TextDecoder();

    let fullText = "";

    while (true) {

      const {
        done,
        value
      } = await reader.read();

      if (done) break;

      const chunk =
        decoder.decode(value);

      fullText += chunk;

      paragraph.innerText =
        fullText;

      chatBox.scrollTop =
        chatBox.scrollHeight;
    }

  } catch (error) {

    console.error(error);

    addMessage(
      "Error getting response.",
      "ai"
    );
  }
}
// -----------------------------------
// BUTTON CLICK
// -----------------------------------

sendBtn.addEventListener(
  "click",
  sendQuestion
);


// -----------------------------------
// ENTER KEY SUPPORT
// -----------------------------------

questionInput.addEventListener(
  "keydown",
  (e) => {

    if (e.key === "Enter") {

      sendQuestion();
    }
  }
);
loadWebsites();