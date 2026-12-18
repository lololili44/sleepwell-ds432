
document.addEventListener("DOMContentLoaded", function () {

    // Get HTML elements
    const startButton = document.getElementById("Start");

    const information =
        document.getElementById("information");

    const errorMessage =
        document.getElementById("erroemeassage");

    const result =
        document.getElementById("result");

    const successMessage =
        document.querySelector(".success-message");

    // Start Now button
    if (startButton && information) {

        startButton.addEventListener("click", function () {

            information.scrollIntoView({
                behavior: "smooth"
            });

        });

    }

    // Scroll to server validation error
    if (errorMessage && errorMessage.textContent.trim() !== "") {

        errorMessage.scrollIntoView({
            behavior: "smooth",
            block: "center"
        });

    }

    // Scroll to saved result
    else if (successMessage && result) {

        result.scrollIntoView({
            behavior: "smooth",
            block: "center"
        });

    }

});
